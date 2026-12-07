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

"""Local end-to-end smoke test for serve.py + harness.py (no Docker needed).

Plays the evaluator: implements the four protocol actions against a scratch
directory, runs the real serve.py against the scripted mock model, and asserts
that (a) the tool loop executes real actions, (b) the deliverable audit gate
bounces a premature `finish`, (c) `done` carries a summary, and (d) usage
frames are reported.

Run:  uv run --with websockets==13.0 python tests/smoke_local.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pathlib
import subprocess
import sys
import tempfile

import websockets

HERE = pathlib.Path(__file__).resolve().parent.parent
PORT_SERVE = 8898
PORT_MODEL = 8899


async def evaluator(
    ws, workdir: pathlib.Path, commands: list[str], outputs: list[str]
):
  """Handles one task session, returning (done_frame, usage_count, log_count)."""
  usage_count = log_count = 0
  done = None
  while True:
    frame = json.loads(await ws.recv())
    kind = frame.get("type")
    if kind == "log":
      log_count += 1
      continue
    if kind == "usage":
      usage_count += 1
      continue
    if kind in ("done", "error"):
      done = frame
      break
    rid = frame.get("id")
    if kind == "exec":
      command = frame.get("command") or ""
      commands.append(command)
      proc = await asyncio.create_subprocess_shell(
          command,
          cwd=str(workdir),
          stdout=asyncio.subprocess.PIPE,
          stderr=asyncio.subprocess.STDOUT,
      )
      out, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
      outputs.append(out.decode("utf-8", "replace")[:20000])
      reply = {
          "type": "result",
          "id": rid,
          "exit_code": proc.returncode,
          "output": out.decode("utf-8", "replace")[:20000],
          "truncated": False,
          "timed_out": False,
      }
    elif kind == "write_file":
      path = workdir / frame.get("path", "")
      path.parent.mkdir(parents=True, exist_ok=True)
      payload = base64.b64decode(frame.get("content_b64") or "")
      mode = "ab" if frame.get("append") else "wb"
      with open(path, mode) as handle:
        handle.write(payload)
      reply = {"type": "result", "id": rid, "ok": True, "size": path.stat().st_size}
    elif kind == "read_file":
      path = workdir / frame.get("path", "")
      try:
        payload = path.read_bytes()
        reply = {
            "type": "result",
            "id": rid,
            "ok": True,
            "content_b64": base64.b64encode(payload).decode(),
            "size": len(payload),
            "truncated": False,
        }
      except OSError as exc:
        reply = {"type": "result", "id": rid, "ok": False, "error": str(exc)}
    else:
      reply = {"type": "result", "id": rid, "ok": False, "error": "unsupported"}
    await ws.send(json.dumps(reply))
  return done, usage_count, log_count


async def main() -> None:
  with tempfile.TemporaryDirectory(prefix="ple-smoke-") as tmp:
    workdir = pathlib.Path(tmp)
    env = {
        **os.environ,
        "PORT": str(PORT_SERVE),
        "MODEL_BASE_URL": f"http://127.0.0.1:{PORT_MODEL}/v1",
        "MODEL_API_KEY": "smoke-key",
        "MODEL_NAME": "mock-model",
        "MAX_TURNS": "12",
        "STOP_BEFORE_SEC": "5",
    }
    model = subprocess.Popen(
        [sys.executable, str(HERE / "tests" / "mock_model_server.py"),
         "--port", str(PORT_MODEL)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    commands: list[str] = []
    outputs: list[str] = []
    serve_log = workdir / "serve.log"
    serve_out = open(serve_log, "wb")  # noqa: SIM115 (closed in finally)
    serve = subprocess.Popen(
        [sys.executable, str(HERE / "serve.py")],
        cwd=str(HERE),
        env=env,
        stdout=serve_out,
        stderr=subprocess.STDOUT,
    )
    try:
      ws = None
      for _ in range(60):
        try:
          ws = await websockets.connect(
              f"ws://127.0.0.1:{PORT_SERVE}", max_size=16 * 2**20,
              ping_interval=None, open_timeout=5,
          )
          break
        except OSError:
          if serve.poll() is not None:
            break
          await asyncio.sleep(0.5)
      if ws is None:
        raise RuntimeError("serve.py never accepted a connection")
      try:
        await ws.send(json.dumps({
            "type": "task",
            "protocol": 1,
            "session": "smoke-1",
            "instruction": (
                "Prepare the engineering summary at report/output.txt (plain "
                "text): the governing load is 42 kN. Save the deliverable at "
                "report/output.txt exactly."
            ),
            "workdir": str(workdir),
            "limits": {
                "agent_timeout_sec": 300,
                "exec_timeout_sec": 60,
                "max_output_bytes": 100000,
                "max_write_bytes": 10000000,
            },
            "mcp_servers": [],
        }))
        done, usage_count, log_count = await evaluator(ws, workdir, commands, outputs)
      finally:
        await ws.close()
    finally:
      serve.terminate()
      model.terminate()
      serve_out.close()

    delivered = workdir / "report" / "output.txt"
    checks = {
        "done frame sent": done is not None and done.get("type") == "done",
        "final message summarizes deliverables": (
            done is not None and "report/output.txt" in (done.get("final_message") or "")
        ),
        "deliverable written by the loop": delivered.is_file()
        and "42 kN" in delivered.read_text(),
        "audit bounce observed (finish before file was rejected once)": any(
            "MISSING report/output.txt" in o for o in outputs
        ) and any("OK report/output.txt" in o for o in outputs),
        "usage frames reported": usage_count >= 1,
        "log frames reported": log_count >= 1,
    }
    for name, ok in checks.items():
      print(f"{'PASS' if ok else 'FAIL'}  {name}")
    if not all(checks.values()):
      print("commands:", *commands, sep="\n  ")
      print("done frame:", done)
      print("serve.log:", serve_log.read_text(errors="replace")[-3000:])
      raise SystemExit(1)
    print("SMOKE OK")


if __name__ == "__main__":
  asyncio.run(main())
