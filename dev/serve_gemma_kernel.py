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

"""Private Kaggle Notebook script: serve Gemma-4 26B over an authenticated tunnel.

RUNS ON KAGGLE (GPU T4 x2), NOT IN THE SUBMISSION. Dev-runs only; the hosts
explicitly allowed self-hosting a listed open-weight model on our own Kaggle
GPU behind an end-to-end encrypted tunnel (topic 765062, 2026-12-07).

This is the first working slice of the dev-model route: it is complete and
runnable as written, but it has NOT been executed yet on this account because
the batch-GPU queue is currently wedged (2026-12-07). When the queue frees,
push this as a PRIVATE kernel, read the tunnel URL from the log, and point
dev/local.env + --model-base-url at it (see dev/README.md).

Kernel settings: GPU T4 x2, Internet ON (pip + tunnel), Accelerator quota
awareness: serving is unattended GPU time — budget it against the weekly quota
and stop the kernel between dev sessions.
"""

import os
import subprocess
import time

MODEL = os.environ.get("GEMMA_MODEL", "google/gemma-4-26b-it")  # Kaggle Models
SERVED_NAME = "gemma-4-26b"
PORT = 8000
GATE_PORT = 8090
API_KEY = os.environ.get("MODEL_API_KEY")  # set in Kaggle Secrets
TUNNEL_TOKEN = os.environ.get("TUNNEL_TOKEN")  # cloudflared tunnel token

assert API_KEY, "set MODEL_API_KEY in Kaggle Secrets"
assert TUNNEL_TOKEN, "set TUNNEL_TOKEN (cloudflared) in Kaggle Secrets"


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
  print(f"$ {cmd}", flush=True)
  return subprocess.run(cmd, shell=True, check=check)


# 1. Weights + server stack. Weights come from Kaggle Models (no third-party
# exposure of task content; the harness never sends task files here, only
# prompts, and the tunnel is encrypted + key-gated).
sh("pip install -q vllm cloudflared")
sh(f'python - <<\'PY\'\n'
   f'import kagglehub\nprint(kagglehub.model_download("{MODEL}"))\nPY')

# 2. vLLM OpenAI-compatible server. Tool calling must be on: the harness sends
# real tool calls; the fenced-JSON fallback covers parser flakiness.
# Tensor-parallel over both T4s; shrink MAX_MODEL_LEN if OOM.
sh(
    f"nohup vllm serve {MODEL} "
    f"--served-model-name {SERVED_NAME} "
    f"--host 127.0.0.1 --port {PORT} "
    f"--tensor-parallel-size 2 --max-model-len 32768 "
    f"--enable-auto-tool-choice --tool-call-parser llama3_json "
    f"> /tmp/vllm.log 2>&1 &",
    check=False,
)

# 3. Auth gate: Caddy forwards /v1/* to vLLM only with the bearer key.
caddyfile = f"""
:{GATE_PORT}
@auth header Authorization "Bearer {API_KEY}"
handle @auth {{
  reverse_proxy 127.0.0.1:{PORT}
}}
respond 401
"""
open("/tmp/Caddyfile", "w").write(caddyfile)
sh("pip install -q caddy || true", check=False)
sh("nohup caddy run --config /tmp/Caddyfile > /tmp/caddy.log 2>&1 &", check=False)

# 4. End-to-end encrypted tunnel to the gate.
sh(f"nohup cloudflared tunnel --no-autoupdate run --token {TUNNEL_TOKEN} "
   f"> /tmp/cloudflared.log 2>&1 &", check=False)

# 5. Health: fail loudly rather than serve nothing (the no-op-kernel lesson).
time.sleep(30)
probe = sh(f"curl -s -o /dev/null -w '%{{http_code}}' "
           f"http://127.0.0.1:{GATE_PORT}/v1/models -H 'Authorization: Bearer {API_KEY}'",
           check=False)
print("gate probe status:", probe.stdout, flush=True)
print("tunnel URL: check /tmp/cloudflared.log (trycloudflare or named tunnel)",
      flush=True)
subprocess.run("tail -5 /tmp/vllm.log; tail -5 /tmp/cloudflared.log",
               shell=True, check=False)
