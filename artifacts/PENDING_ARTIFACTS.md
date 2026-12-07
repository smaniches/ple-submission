# artifacts/ — PLACEHOLDER, NOT EVAL OUTPUT

**This directory contains NO evaluation output yet.** No dev-set artifacts have
been generated, because the dev-model endpoint (self-hosted Gemma-4-26B on our
Kaggle GPU) was not yet running when the harness was built (2026-12-07; the
account's batch-GPU queue is wedged — see `dev/README.md`).

Nothing here may be presented as `eval/run.py` output. Before submission:

1. Bring up the dev model (`dev/README.md`) and run the dev set:

   ```bash
   uv run python eval/run.py ../ple-submission --env-file dev/local.env \
       --model-base-url https://<tunnel-host>/v1
   ```

2. `eval/run.py` **overwrites this directory** with one folder per dev task
   (`files/`, `final_message.md`, top-level `manifest.json`). Delete this
   placeholder file at that point.

3. Verify and commit everything together:

   ```bash
   uv run python -m kit artifacts ../ple-submission
   git -A && git commit -m "dev artifacts"
   ```

Rules the real artifacts must satisfy (server-enforced): unpacked directory,
≤ 512 MiB and ≤ 10,000 files, no Git LFS, no symlinks, no per-task file over
95 MiB, generated only by `eval/run.py` from the committed harness — never
edited or assembled by hand.
