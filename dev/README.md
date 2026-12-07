# Dev-model route: self-hosted Gemma-4 26B on our own Kaggle GPU (dev runs only)

Host ruling (Addison, Kaggle topic 765062, 2026-12-07): **self-hosting a
listed open-weight model (Gemma 4 26B) on your own Kaggle Notebook GPU,
tunneled end-to-end encrypted, is ALLOWED for dev runs.** Stage 2 runs on
`google-cloud/gemma-4-26b` through the evaluator proxy with Google's key; the
tunnel is strictly for local development.

Why Gemma-4-26B for both legs: the dev model and the Stage-2 target are then
the same weights, so dev measurements transfer without a model-family caveat,
and the score-vs-cost curve we measure in dev is the curve that decides the
Stage-2 Pareto placement. (It is also the cheapest tier: the published table
has Carbon $4/$20, Neon $3/$15, Hydrogen $1.50/$7.50 per Mtok in/out.)

## Topology

```
 Mac (eval/run.py harness container)          Kaggle Notebook (T4 x2, PRIVATE)
 |  --model-base-url https://<tunnel>/v1 -->  |  vLLM OpenAI server 127.0.0.1:8000
 |  Authorization: Bearer $MODEL_API_KEY      |  Caddy auth gate 127.0.0.1:8090
                                              |  cloudflared tunnel (TLS, token auth)
```

- Everything is private: kernel visibility PRIVATE, tunnel requires the bearer
  key in `dev/local.env` (never committed).
- End-to-end encrypted tunnel (Cloudflare Tunnel or WireGuard/Tailscale). The
  Caddy gate in `host/Caddyfile` returns 401 without `MODEL_API_KEY`, so an
  intercepted tunnel URL is useless without the key.
- The kernel must set vLLM's `--enable-auto-tool-choice` and a tool-call parser
  so the model can emit real tool calls; the harness's fenced-JSON fallback
  covers parser flakiness.

## Kernel wiring (`serve_gemma_kernel.py`)

One private Kaggle Notebook (GPU T4 x2; adjust `MAX_MODEL_LEN` to fit — 26B A4B
at bf16 needs the two T4s with `--tensor-parallel-size 2` and
`--max-model-len 32768` or quantized weights):

1. Install: `pip install -q vllm cloudflared` (internet on for install; this is
   a dev-serving kernel, not a scored competition kernel).
2. Weights from Kaggle Models (`KAGGLE/model/gemma-4-26b-it` — exact slug per
   the Kaggle Models page) or `kagglehub.model_download`; no HF training-data
   exposure (keeps us out of the AI-Studio data-exposure risk entirely).
3. `vllm serve` on `127.0.0.1:8000`, `--served-model-name gemma-4-26b`,
   `--enable-auto-tool-choice --tool-call-parser <parser>`.
4. Caddy gate on `127.0.0.1:8090` + `cloudflared tunnel run` with the token in
   kernel secrets (see `host/cloudflared.yml`).
5. Print the tunnel URL once to the kernel log.

Weekly GPU quota is the binding constraint (~30 h/week on this account); a dev
sweep of the 29 dev tasks at ~15-40 min/task needs ~12-19 GPU-hours per full
pass, so plan two passes max per week and prefer single-task reruns
(`eval/run.py --tasks <id>`) while iterating.

## Dev-run commands (from a clone of google-research/ple)

```bash
cp dev/local.env.example dev/local.env     # fill MODEL_API_KEY
uv run python -m kit check ../ple-submission --env-file dev/local.env \
    --model-base-url https://<tunnel-host>/v1
uv run python eval/run.py ../ple-submission --env-file dev/local.env \
    --model-base-url https://<tunnel-host>/v1 --tasks <dev-task-id>
uv run python eval/run.py ../ple-submission --env-file dev/local.env \
    --model-base-url https://<tunnel-host>/v1            # full 29-task pass
```

Judge setup for dev grading (`JUDGE_BASE_URL/JUDGE_API_KEY/JUDGE_MODEL` in
`local.env`): rubric tasks need an LLM judge; per the rules we document which
judge we used. Plan: the same self-hosted Gemma endpoint as `JUDGE_MODEL` for
cheap dev triage passes, and a frontier judge (Claude Opus 5.5 via the Kaggle
Model Proxy, whose $10/day dev-run eligibility is still unanswered in topic
762866) for the final artifact generation. Every judge choice is recorded in
the writeup as required.

## Reproducibility discipline (Stage 2 re-runs a random dev sample live)

- Pin everything: vLLM version, model weights digest, `--seed`/temperature 0
  where supported, harness commit = artifacts commit (the server hashes harness
  files into `manifest.json`).
- Keep `dev/receipts/` with per-task run logs and token/cost counts; a dev
  sample re-run must reproduce within judge noise, not be a hard-coded output.
- Never edit `artifacts/` by hand — regenerate with `eval/run.py`.
