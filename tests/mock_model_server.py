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

"""Mock OpenAI-compatible model server for local smoke tests (no GPU, no key).

Scripted trajectory that deliberately exercises the harness gates:

  step 0: exec `ls`                      (inventory)
  step 1: finish WITHOUT the deliverable (the audit gate must bounce this)
  step 2: write_file the deliverable     (after the audit message)
  step 3: finish                         (accepted)

Usage: python3 tests/mock_model_server.py --port 8899
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

STEP = 0


class Handler(BaseHTTPRequestHandler):
  """Serves POST /v1/chat/completions with a scripted assistant turn."""

  def do_POST(self):  # noqa: N802 (http.server API)
    global STEP
    length = int(self.headers.get("Content-Length") or 0)
    request = json.loads(self.rfile.read(length) or b"{}")
    assert request.get("model"), "request must carry a model"
    assert request.get("messages"), "request must carry messages"
    if STEP == 0:
      message = {
          "role": "assistant",
          "content": "Let me look around first.",
          "tool_calls": [{
              "id": "call_1",
              "type": "function",
              "function": {
                  "name": "exec",
                  "arguments": json.dumps({"command": "ls -la", "timeout_sec": 30}),
              },
          }],
      }
    elif STEP == 1:
      message = {
          "role": "assistant",
          "content": "Done.",
          "tool_calls": [{
              "id": "call_2",
              "type": "function",
              "function": {
                  "name": "finish",
                  "arguments": json.dumps({"summary": "All done (no file yet)."}),
              },
          }],
      }
    elif STEP == 2:
      message = {
          "role": "assistant",
          "content": "Writing the deliverable now.",
          "tool_calls": [{
              "id": "call_3",
              "type": "function",
              "function": {
                  "name": "write_file",
                  "arguments": json.dumps({
                      "path": "report/output.txt",
                      "content": "smoke deliverable: 42 kN\n",
                  }),
              },
          }],
      }
    else:
      message = {
          "role": "assistant",
          "content": "",
          "tool_calls": [{
              "id": "call_4",
              "type": "function",
              "function": {
                  "name": "finish",
                  "arguments": json.dumps(
                      {"summary": "Delivered report/output.txt."}
                  ),
              },
          }],
      }
    STEP += 1
    payload = json.dumps({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "model": request["model"],
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {
            "prompt_tokens": 1234,
            "completion_tokens": 56,
            "total_tokens": 1290,
        },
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
  parser.add_argument("--port", type=int, default=8899)
  args = parser.parse_args()
  server = HTTPServer(("127.0.0.1", args.port), Handler)
  print(f"mock model on 127.0.0.1:{args.port}", flush=True)
  server.serve_forever()


if __name__ == "__main__":
  main()
