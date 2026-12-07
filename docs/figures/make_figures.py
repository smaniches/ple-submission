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

"""Generates the three writeup figures from documented, logged numbers ONLY.

Every data point below is traceable to a dated entry in the campaign logs
(comps/PLAYBOOK.md, comps/pele_hfe_scout_1207/REPORT.md). No PLE dev-set scores
exist yet (dev-model runs pending); the figures say so explicitly instead of
inventing numbers.

Run: uv run --with matplotlib python docs/figures/make_figures.py
"""

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "figure.dpi": 200})


def box(ax, x, y, w, h, text, fc="#eef3fb", ec="#3b6ea5", fs=8.2, bold=False):
  ax.add_patch(FancyBboxPatch(
      (x, y), w, h, boxstyle="round,pad=0.012", linewidth=1.2,
      edgecolor=ec, facecolor=fc,
  ))
  ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
          fontsize=fs, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, text="", color="#3b6ea5", style="-|>"):
  ax.add_patch(FancyArrowPatch(
      (x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
      linewidth=1.1, color=color,
  ))
  if text:
    ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, text, ha="center",
            fontsize=6.8, color=color)


def figure1_architecture() -> None:
  fig, ax = plt.subplots(figsize=(7.6, 4.6))
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")
  ax.set_title("Figure 1 — Harness architecture and gate pipeline "
               "(Stage 2 topology shown; dev runs swap only the model leg)",
               fontsize=9.5, weight="bold", pad=12)

  # Top row: the evaluator <-> harness <-> task container data path.
  box(ax, 0.02, 0.80, 0.20, 0.17,
      "Evaluator\nWebSocket task frame\n(instruction, limits,\nmcp_servers)",
      fc="#f6e8e4", ec="#a5432f", fs=7.6)
  box(ax, 0.28, 0.80, 0.22, 0.17,
      "serve.py + taskbridge.py\nprotocol v1\nexec | read_file |\nwrite_file | http",
      fc="#eef3fb", fs=7.6)
  box(ax, 0.56, 0.80, 0.20, 0.17,
      "Task container\n(2 CPU / 4 GB,\nno network,\nproject files)",
      fc="#f6e8e4", ec="#a5432f", fs=7.6)
  box(ax, 0.82, 0.80, 0.16, 0.17,
      "MCP servers\n(in-container,\nStreamable HTTP)",
      fc="#f6e8e4", ec="#a5432f", fs=7.2)
  arrow(ax, 0.22, 0.885, 0.278, 0.885, "task")
  arrow(ax, 0.50, 0.885, 0.558, 0.885, "actions")
  arrow(ax, 0.76, 0.885, 0.818, 0.885, "http")

  # Left panel: the gated agent loop.
  box(ax, 0.02, 0.06, 0.36, 0.66, "", fc="#e9f5ea", ec="#2f7d3a")
  ax.text(0.20, 0.685, "harness.py — gated agent loop", ha="center",
          fontsize=8.6, weight="bold")
  steps = [
      ("1  Triage: inventory + deliverable\n     checklist (harness-owned)", 0.575),
      ("2  Plan: compute numerics as\n     scripts; keep intermediates", 0.475),
      ("3  Write-early: draft every\n     deliverable at its exact path", 0.375),
      ("4  Verify: units, code clauses,\n     write receipts, no-op canary", 0.275),
      ("5  AUDIT GATE: shell-check every\n     checklist path; bounce gaps", 0.175),
  ]
  for text, y in steps:
    box(ax, 0.045, y, 0.255, 0.085, text, fc="#f4faf5", ec="#2f7d3a", fs=6.7)
  arrow(ax, 0.30, 0.2175, 0.30, 0.5175, "", color="#a5432f")
  ax.text(0.348, 0.3675, "missing: fix & re-verify", rotation=90,
          ha="center", va="center", fontsize=6.4, color="#a5432f")
  ax.text(0.20, 0.095, "always ends: done + summary before the deadline",
          ha="center", fontsize=6.6, style="italic")

  # Model leg.
  box(ax, 0.44, 0.36, 0.24, 0.28,
      "ModelClient (OpenAI-compatible)\nretries 429/5xx, never 400\n"
      "usage frames + cost ledger\ncompaction at token budget\n"
      "tool calls or fenced-JSON fallback", fc="#eef3fb", fs=6.8)
  arrow(ax, 0.38, 0.55, 0.438, 0.55, "prompts / tool results")
  arrow(ax, 0.438, 0.42, 0.38, 0.42, "", color="#2f7d3a")
  ax.text(0.409, 0.398, "actions", ha="center", fontsize=6.4, color="#2f7d3a")

  box(ax, 0.72, 0.52, 0.26, 0.13,
      "Stage 2: egress proxy ->\ngoogle-cloud/gemma-4-26b\n(Google-supplied key)",
      fc="#f9f2dc", ec="#8a6d1f", fs=7.2)
  box(ax, 0.72, 0.30, 0.26, 0.15,
      "Dev only (host-ruled allowed):\ncloudflared tunnel -> Caddy\n"
      "auth gate -> vLLM Gemma-4-26B\non our Kaggle GPU",
      fc="#f9f2dc", ec="#8a6d1f", fs=7.0)
  arrow(ax, 0.68, 0.56, 0.718, 0.585, "")
  arrow(ax, 0.68, 0.44, 0.718, 0.375, "")
  ax.text(0.70, 0.49, "MODEL_BASE_URL\n(same interface, both legs)",
          ha="center", fontsize=6.3, color="#3b6ea5")

  # Session flow into the loop.
  arrow(ax, 0.28, 0.798, 0.24, 0.722, "task session")
  box(ax, 0.44, 0.08, 0.54, 0.14,
      "Failure guards: no task without a `done` frame (timeout = 0.0),\n"
      "no finish accepted while checklist paths are missing,\n"
      "no metric reported without its provenance",
      fc="#f6e8e4", ec="#a5432f", fs=7.0)
  fig.savefig(OUT / "fig1_architecture.png", bbox_inches="tight")
  plt.close(fig)


def figure2_score_vs_cost() -> None:
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
  fig.suptitle("Figure 2 — Score vs. compute budget from logged experiments "
               "(PLE dev budget ladder overlays here after dev runs)",
               fontsize=8.8, weight="bold", y=1.04)

  # Panel A: Gemma-4 stochastic-draw experiment (scout/agent log 2026-11-29):
  # bundle mean score vs number of evaluation draws. Same-config draws span
  # 0.06-0.24 (95% CI 0.08-0.28); means sit flat at 0.15-0.17.
  draws = [4, 6, 8, 10]
  means = [0.160, 0.167, 0.156, 0.166]
  labels = ["SuperAgent V8", "Caveman", "flexonafft V10", "Budget-fit V5"]
  ax1.plot(draws, means, "o-", color="#3b6ea5")
  offsets = [(0, 6), (0, 6), (0, -12), (-26, 8)]
  for x, y, s, off in zip(draws, means, labels, offsets):
    ax1.annotate(s, (x, y), textcoords="offset points", xytext=off,
                 ha="center", fontsize=6.5)
  ax1.axhspan(0.08, 0.28, color="#3b6ea5", alpha=0.12,
              label="same-config draw band (0.08-0.28)")
  ax1.axhline(0.138, color="#a5432f", ls="--", lw=1,
              label="Stage-2 prize gate (0.138)")
  ax1.set(xlabel="evaluation draws per config (compute budget)",
          ylabel="measured score")
  ax1.set_title("A. Stochastic scorer: draws narrow error\n"
                "bars, not the mean (plateau ~0.16)", fontsize=7.8)
  ax1.legend(fontsize=6.2, loc="lower right")
  ax1.set_ylim(0.04, 0.30)

  # Panel B: Santa-2026 verified-fire campaign (PLAYBOOK 2026-11-26..28):
  # champion score (lower better) vs cumulative referee-verified submissions.
  fires = [0, 47, 83, 87, 96]
  score = [127840, 127306, 126908, 126837, 126800]
  ax2.plot(fires, score, "s-", color="#2f7d3a")
  ax2.axhline(125065, color="#8a6d1f", ls=":", lw=1.2,
              label="public fixed point 125065 (703 banks, 0/81 accepted)")
  ax2.set(xlabel="referee-verified submissions (compute budget)",
          ylabel="champion score (lower is better)")
  ax2.set_title("B. Deterministic lane: harvest+referee pays,\n"
                "local search measured 0 (3.7 h no-op runs)", fontsize=7.8)
  ax2.legend(fontsize=6.2)
  ax2.annotate("plateau: rank-1 constructor still\n2,485 instructions better",
               (96, 126800), textcoords="offset points", xytext=(-52, 24),
               fontsize=6.3)

  fig.text(0.5, -0.06,
           "Stage-2 cost axis (published price table, $/Mtok in/out): "
           "Carbon 4/20 · Neon 3/15 · Hydrogen 1.5/7.5. "
           "Sources: campaign logs 2026-11-26..12-07 (see writeup refs).",
           ha="center", fontsize=6.5)
  fig.savefig(OUT / "fig2_score_vs_cost.png", bbox_inches="tight")
  plt.close(fig)


def figure3_failure_taxonomy() -> None:
  cats = [
      ("Silent no-op / never actually ran", 5),
      ("Stochastic scorer read as signal", 5),
      ("OOD / metric collapse", 5),
      ("Claim inflation / precision ghosts", 5),
      ("Harness-vs-board truth mismatch", 4),
      ("Fork/absorption non-transfer", 4),
  ]
  # Incident counts under a stated rule: one logged, measured failure = one
  # incident (campaign logs 2026-11-01..12-07; each bar's members listed in the
  # writeup). PLE dev-task failure counts will replace this breakdown once the
  # 29 dev tasks run.
  fig, ax = plt.subplots(figsize=(7.2, 3.1))
  names = [c for c, _ in cats]
  vals = [v for _, v in cats]
  bars = ax.barh(names, vals, color=[
      "#a5432f", "#8a6d1f", "#3b6ea5", "#7a5aa8", "#2f7d3a", "#666666"])
  for b, v in zip(bars, vals):
    ax.text(b.get_width() + 0.08, b.get_y() + b.get_height() / 2, str(v),
            va="center", fontsize=8)
  ax.set(xlabel="documented measured-failure incidents "
                "(one dated log entry each)", xlim=(0, 6.2),
         title="Figure 3 — Failure taxonomy of measured dead-ends "
               "(28 incidents; PLE dev breakdown pending dev runs)")
  ax.tick_params(axis="y", labelsize=7.5)
  fig.savefig(OUT / "fig3_failure_taxonomy.png", bbox_inches="tight")
  plt.close(fig)


if __name__ == "__main__":
  figure1_architecture()
  figure2_score_vs_cost()
  figure3_failure_taxonomy()
  print("wrote", sorted(p.name for p in OUT.glob("*.png")))
