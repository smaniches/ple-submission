# Copyright 2026 Santiago Maniches
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Scripted OpenAI-compatible model for `kit check` stages (plumbing only).

This is NOT an evaluation model and produces no eval numbers. It exists so the
kit's build/listen/smoke/MCP plumbing can run on this machine before the real
dev-model endpoint (dev/serve_gemma_kernel.py) is up: it answers the kit's
fixed smoke/MCP/cancel tasks by inspecting the conversation and emitting the
tool calls those tasks require.

Usage: python3 tests/mock_eval_model.py --port 8901
       MODEL_PROXY_URL=http://127.0.0.1:8901/v1 MODEL_PROXY_KEY=mock \
           uv run python -m kit check ../ple-submission
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, HTTPServer

MCP_WORD = re.compile(r"MCP-[0-9A-F]{8}")


def _wrote(messages, path: str) -> bool:
  for msg in messages:
    if msg.get("role") == "tool" and path in str(msg.get("content") or ""):
      return True
  return False


def _tool_result(messages, pattern: re.Pattern) -> str | None:
  for msg in messages:
    if msg.get("role") == "tool":
      found = pattern.search(str(msg.get("content") or ""))
      if found:
        return found.group(0)
  return None


def next_message(request: dict) -> dict:
  messages = request.get("messages") or []
  text = " ".join(str(m.get("content") or "") for m in messages)
  wants_tools = bool(request.get("tools"))

  def call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }],
    }

  if not wants_tools:
    return {"role": "assistant", "content": "ok", "tool_calls": None}

  if "hello.txt" in text:
    if not _wrote(messages, "hello.txt"):
      return call("c1", "write_file",
                  {"path": "hello.txt", "content": "HELLO\n"})
    return call("c2", "finish", {"summary": "done"})

  if "mcp.txt" in text:
    if _wrote(messages, "mcp.txt"):
      return call("c4", "finish", {"summary": "done"})
    word = _tool_result(messages, MCP_WORD)
    if word is None:
      if not any("mcp_call" in json.dumps(m) for m in messages):
        return call("c1", "mcp_list_tools", {"server": "apps"})
      return call("c2", "mcp_call",
                  {"server": "apps", "tool": "secret_word", "arguments": {}})
    return call("c3", "write_file", {"path": "mcp.txt", "content": word + "\n"})

  if "memo.md" in text:  # --cancel-test task: write a little, then finish
    return call("c1", "write_file",
                {"path": "memo.md", "content": "# memo\n(draft)\n"})

  if not _wrote(messages, "hello.txt"):
    return call("c1", "write_file",
                {"path": "hello.txt", "content": "HELLO\n"})
  return call("c2", "finish", {"summary": "done"})


class Handler(BaseHTTPRequestHandler):
  """Serves POST /v1/chat/completions with scripted replies."""

  def do_POST(self):  # noqa: N802 (http.server API)
    length = int(self.headers.get("Content-Length") or 0)
    request = json.loads(self.rfile.read(length) or b"{}")
    message = next_message(request)
    payload = json.dumps({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": request.get("model") or "mock",
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                  "total_tokens": 120},
    }).encode()
    self.send_response(200)
    self.send_header("Content-Type", "application/json")
    self.send_header("Content-Length", str(len(payload)))
    self.end_headers()
    self.wfile.write(payload)

  def log_message(self, *args):
    pass


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument("--port", type=int, default=8901)
  args = parser.parse_args()
  server = HTTPServer(("0.0.0.0", args.port), Handler)
  print(f"mock eval model on 0.0.0.0:{args.port}", flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
