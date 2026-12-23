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

"""Claude backend. Accepts the same Gemini-style contents and configs as gemini_utils."""

import base64
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

import anthropic
import dotenv

dotenv.load_dotenv(os.path.join(os.path.dirname(__file__), "../.env"))

MAX_TOKENS = 64000
MAX_CONTINUATIONS = 10

_client = None
_client_lock = threading.Lock()


def is_claude_model(model_name: str) -> bool:
    return model_name.lower().startswith("claude")


def get_claude_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = anthropic.Anthropic()
    return _client


def _to_block(part: Any) -> Dict[str, Any]:
    if isinstance(part, str):
        return {"type": "text", "text": part}
    if getattr(part, "text", None) is not None:
        return {"type": "text", "text": part.text}
    blob = getattr(part, "inline_data", None)
    if blob is not None:
        kind = "document" if blob.mime_type == "application/pdf" else "image"
        return {
            "type": kind,
            "source": {
                "type": "base64",
                "media_type": blob.mime_type,
                "data": base64.standard_b64encode(blob.data).decode("ascii"),
            },
        }
    raise TypeError(f"Unsupported content part for Claude: {type(part)}")


def _build_request(contents: Any, model_name: str, configs: Optional[Dict[str, Any]]):
    configs = configs or {}
    if not isinstance(contents, list):
        contents = [contents]
    blocks = [_to_block(p) for p in contents]
    # Empty text blocks are rejected by the API.
    blocks = [b for b in blocks if b["type"] != "text" or b["text"].strip()]

    request = {
        "model": model_name,
        "max_tokens": MAX_TOKENS,
        "messages": [{"role": "user", "content": blocks}],
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "betas": ["server-side-fallback-2026-07-01"],
        "fallbacks": "default",
    }
    # temperature is deliberately dropped: current Claude models reject it.
    if configs.get("system_instruction"):
        request["system"] = configs["system_instruction"]
    if any(getattr(t, "google_search", None) is not None for t in configs.get("tools", [])):
        request["tools"] = [{"type": "web_search_20260318", "name": "web_search"}]
    return request


def _generate_text(request: Dict[str, Any]) -> str:
    messages = list(request["messages"])
    text = []
    for _ in range(MAX_CONTINUATIONS):
        with get_claude_client().beta.messages.stream(
            **{**request, "messages": messages}
        ) as stream:
            response = stream.get_final_message()
        text.extend(b.text for b in response.content if b.type == "text")
        if response.stop_reason != "pause_turn":
            break
        messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason != "end_turn":
        raise ValueError(f"Claude stopped early: {response.stop_reason}")
    return "".join(text)


def call_claude_with_contents(
    contents: Any,
    model_name: str,
    max_retries: int = 5,
    base_interval_sec: int = 5,
    result_parsing_func: Optional[Callable] = None,
    generation_configs: Optional[Dict[str, Any]] = None,
    check_parsed_response_not_none: bool = True,
):
    request = _build_request(contents, model_name, generation_configs)
    for attempt in range(max_retries):
        try:
            raw = _generate_text(request)
            parsed = result_parsing_func(raw) if result_parsing_func else raw
            if check_parsed_response_not_none and parsed is None:
                raise ValueError(f"Parsed response is None. Raw response:\n{raw}")
            return {"raw_response": raw, "parsed_response": parsed}
        except (
            anthropic.BadRequestError,
            anthropic.AuthenticationError,
            anthropic.PermissionDeniedError,
            anthropic.NotFoundError,
            TypeError,  # bad input or no credentials
        ):
            raise
        except Exception as e:
            print(f"Warning: Claude call failed on attempt {attempt + 1} of {max_retries}: {e}")
            if attempt + 1 == max_retries:
                raise
            time.sleep(base_interval_sec * 2**attempt)
