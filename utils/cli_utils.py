# Added in a community fork of google-research/paper-orchestra.
# This file is not part of the original Google release.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runs prompts through a locally installed agent CLI, using its own login.

Model names: cli/claude, cli/codex, cli/agy, optionally cli/<tool>/<model>.
"""

import os
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import pymupdf

TIMEOUT_SEC = int(os.getenv("PAPER_ORCHESTRA_CLI_TIMEOUT", "1800"))
MAX_PDF_PAGES = 20
_slots = threading.Semaphore(int(os.getenv("PAPER_ORCHESTRA_CLI_CONCURRENCY", "3")))


def is_cli_model(model_name: str) -> bool:
    return model_name.lower().startswith("cli/")


def _materialize(contents: Any, workdir: str):
    """Turns contents into prompt text plus image files inside workdir."""
    if not isinstance(contents, list):
        contents = [contents]
    texts: List[str] = []
    images: List[str] = []

    def add_image(data: bytes, ext: str):
        path = os.path.join(workdir, f"image_{len(images) + 1}.{ext}")
        with open(path, "wb") as f:
            f.write(data)
        images.append(path)

    for part in contents:
        if isinstance(part, str):
            texts.append(part)
        elif getattr(part, "text", None) is not None:
            texts.append(part.text)
        elif getattr(part, "inline_data", None) is not None:
            blob = part.inline_data
            if blob.mime_type == "application/pdf":
                with pymupdf.open(stream=blob.data, filetype="pdf") as doc:
                    body = "\n".join(page.get_text() for page in doc)
                    for page in list(doc)[:MAX_PDF_PAGES]:
                        add_image(page.get_pixmap(dpi=80).tobytes("png"), "png")
                texts.append(f"<paper_text>\n{body}\n</paper_text>")
            else:
                add_image(blob.data, blob.mime_type.split("/")[-1])
        else:
            raise TypeError(f"Unsupported content part: {type(part)}")
    return "\n\n".join(texts), images


def _run(tool: str, model: str, system: str, prompt: str, images: List[str], search: bool, workdir: str) -> str:
    stdin = None
    out_file = None
    if images and tool != "codex":
        names = ", ".join(os.path.basename(p) for p in images)
        prompt = f"First read these image files in the current directory: {names}\n\n{prompt}"
    if tool != "claude":
        if system:
            prompt = f"{system}\n\n{prompt}"
        prompt = (
            "Reply with the requested output only, as your final message. "
            "Do not create or edit files and do not run commands.\n\n" + prompt
        )

    if tool == "claude":
        tools = ["Read"] + (["WebSearch"] if search else [])
        cmd = ["claude", "-p", "--safe-mode", "--no-session-persistence",
               "--permission-mode", "dontAsk", "--tools", ",".join(tools)]
        if search:
            cmd += ["--allowedTools", "WebSearch"]
        if system:
            cmd += ["--system-prompt", system]
        stdin = prompt
    elif tool == "codex":
        out_file = os.path.join(workdir, "last_message.txt")
        cmd = ["codex", "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
               "-s", "read-only", "-C", workdir, "-o", out_file,
               "-c", 'web_search="live"' if search else 'web_search="disabled"']
        for image in images:
            cmd += ["-i", image]
        stdin = prompt
    elif tool == "agy":
        cmd = ["agy", "--sandbox", "--disable-slash-commands"]
    else:
        raise TypeError(f"Unknown CLI tool '{tool}'. Use claude, codex or agy.")

    if model:
        cmd += ["--model", model]
    if tool == "codex":
        cmd.append("-")
    if tool == "agy":
        cmd += ["-p", prompt]

    with _slots:
        result = subprocess.run(
            cmd, input=stdin, cwd=workdir, capture_output=True, text=True,
            timeout=TIMEOUT_SEC,
            stdin=subprocess.DEVNULL if stdin is None else None,
        )
    text = result.stdout
    if out_file:
        text = ""
        if os.path.exists(out_file):
            with open(out_file, encoding="utf-8") as f:
                text = f.read()
    if result.returncode != 0 or not text.strip():
        detail = (result.stderr or result.stdout)[-2000:]
        raise RuntimeError(f"{tool} exited with {result.returncode}: {detail}")
    return text.strip()


def call_cli_with_contents(
    contents: Any,
    model_name: str,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    result_parsing_func: Optional[Callable] = None,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
):
    configs = generation_configs or {}
    _, tool, *rest = model_name.split("/", 2)
    model = rest[0] if rest else ""
    search = any(getattr(t, "google_search", None) is not None for t in configs.get("tools", []))

    for attempt in range(max_retries):
        try:
            with tempfile.TemporaryDirectory() as workdir:
                prompt, images = _materialize(contents, workdir)
                raw = _run(tool.lower(), model, configs.get("system_instruction", ""),
                           prompt, images, search, workdir)
            parsed = result_parsing_func(raw) if result_parsing_func else raw
            if check_parsed_response_not_none and parsed is None:
                raise ValueError(f"Parsed response is None. Raw response:\n{raw}")
            return {"raw_response": raw, "parsed_response": parsed}
        except (TypeError, FileNotFoundError):
            raise
        except Exception as e:
            print(f"Warning: {model_name} call failed on attempt {attempt + 1} of {max_retries}: {e}")
            if attempt + 1 == max_retries:
                raise
            time.sleep(base_interval_sec * 2**attempt)
