"""CLI: render an eval_results.json into a markdown report + benchmark chart PNG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import RESULTS_DIR

PALETTE = {
    "bg": "#eef0f3",
    "fg": "#0b0c0e",
    "accent": "#1f2de6",
    "muted": "#8a93a6",
    "mid": "#5a6480",
}
ARM_COLORS = {
    "filinggraph": "#1f2de6",
    "matched_nograph": "#2b6cb0",
    "hybrid_rag": "#5a6480",
    "vector_rag": "#8a93a6",
}
ARM_COLOR_FALLBACKS = ["#1f2de6", "#2b6cb0", "#5a6480", "#8a93a6", "#0b0c0e"]

TOPOLOGIES = ["cross_company", "cross_year", "intra_doc"]


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _ci(ci: list[float] | None) -> str:
    return "n/a" if not ci else f"[{_pct(ci[0])}, {_pct(ci[1])}]"


def render_markdown(payload: dict[str, Any], ablation: dict[str, Any] | None = None) -> str:
    lines: list[str] = []
    lines.append("# FilingGraph Benchmark Report")
    lines.append("")
    lines.append(
        f"- Benchmark: **{payload.get('benchmark', 'n/a')}**\n"
        f"- Evaluated questions: **{payload.get('evaluated_questions', 'n/a')}** "
        f"(n_per_topology={payload.get('n_per_topology')}, seed={payload.get('seed')})\n"
        f"- Corpus chunks: {payload.get('corpus_chunks', 'n/a')}\n"
        f"- QA model: `{payload.get('qa_model', 'n/a')}` | Judge: `{payload.get('judge_model', 'n/a')}` "
        f"| Embedder: `{payload.get('embed_model', 'n/a')}`\n"
        f"- Generated: {payload.get('generated_at', 'n/a')}"
    )
    lines.append("")

    summaries: dict[str, Any] = payload.get("summaries", {})
    lines.append("## Overall")
    lines.append("")
    lines.append(
        "| Arm | N | Correct | Partial | Wrong | Unscored | Strict Acc | 95% CI | "
        "Mean Score | 95% CI | All-Hops Recall | Hop Recall | Mean Cost $ | p50 (s) | p95 (s) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, s in summaries.items():
        lines.append(
            f"| {arm} | {s.get('n')} | {s.get('correct')} | {s.get('partial')} | {s.get('wrong')} | "
            f"{s.get('unscored')} | {_pct(s.get('strict_accuracy'))} | {_ci(s.get('strict_accuracy_ci95'))} | "
            f"{_pct(s.get('mean_score'))} | {_ci(s.get('mean_score_ci95'))} | "
            f"{_pct(s.get('all_hops_recall'))} | {_pct(s.get('hop_recall'))} | "
            f"{s.get('mean_cost_usd', 0):.5f} | {s.get('p50_latency_s', 0):.2f} | {s.get('p95_latency_s', 0):.2f} |"
        )
    lines.append("")

    lines.append("## By Topology")
    lines.append("")
    lines.append("| Arm | Topology | n | Strict Acc | Mean Score | All-Hops Recall | Hop Recall | Mean Cost $ | Mean Latency (s) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for arm, s in summaries.items():
        for topo, ts in (s.get("by_topology") or {}).items():
            lines.append(
                f"| {arm} | {topo} | {ts.get('n')} | {_pct(ts.get('strict_accuracy'))} | "
                f"{_pct(ts.get('mean_score'))} | {_pct(ts.get('all_hops_recall'))} | "
                f"{_pct(ts.get('hop_recall'))} | {ts.get('mean_cost_usd', 0):.5f} | {ts.get('mean_latency_s', 0):.2f} |"
            )
    lines.append("")

    lines.append("## By Hop Count")
    lines.append("")
    lines.append("| Arm | Hops | n | Strict Acc | Mean Score | All-Hops Recall |")
    lines.append("|---|---|---|---|---|---|")
    for arm, s in summaries.items():
        for hop, hs in (s.get("by_hops") or {}).items():
            lines.append(
                f"| {arm} | {hop} | {hs.get('n')} | {_pct(hs.get('strict_accuracy'))} | "
                f"{_pct(hs.get('mean_score'))} | {_pct(hs.get('all_hops_recall'))} |"
            )
    lines.append("")

    paired = payload.get("paired") or {}
    if paired:
        lines.append("## Paired Comparison")
        lines.append("")
        for k, p in paired.items():
            sb = p.get("strict_better", 0)
            sw = p.get("strict_worse", 0)
            st = p.get("strict_tied", 0)
            lines.append(
                f"- **{k}**: strict W/L/T = **{sb}/{sw}/{st}**, soft-score W/L/T = **{p.get('better')}/{p.get('worse')}/{p.get('tied')}** | "
                f"strict acc diff = {_pct(p.get('strict_accuracy_diff'))} CI={p.get('strict_accuracy_diff_ci95')} | "
                f"score diff = {_pct(p.get('mean_score_diff'))} CI={p.get('mean_score_diff_ci95')}"
            )
        lines.append("")

    if ablation and ablation.get("summaries"):
        lines.append("## Full 371-Question Deterministic Retrieval Ablation (All Official Real Estate Test Questions)")
        lines.append("")
        lines.append(
            "Zero-LLM retrieval isolation holding dense embeddings, BM25, company/year metadata, focused sub-queries, "
            "and balanced quotas 100% identical between `matched_nograph` (`graph_mode='none'`) and graph arms:"
        )
        lines.append("")
        lines.append("| Arm | N | All-Hops Recall | 95% CI | Hop Recall | Cross-Company | Cross-Year | Intra-Doc | Max Ctx Chars |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for arm, s in ablation["summaries"].items():
            bt = s.get("by_topology") or {}
            cc = bt.get("cross_company", {})
            cy = bt.get("cross_year", {})
            id_ = bt.get("intra_doc", {})
            lines.append(
                f"| `{arm}` | {s.get('n')} | {s.get('all_hops_hits')}/{s.get('n')} ({_pct(s.get('all_hops_recall'))}) | "
                f"{_ci(s.get('all_hops_recall_ci95'))} | {_pct(s.get('hop_recall'))} | "
                f"{_pct(cc.get('all_hops_recall'))} | {_pct(cy.get('all_hops_recall'))} | {_pct(id_.get('all_hops_recall'))} | "
                f"{s.get('max_context_chars_observed', 0)} |"
            )
        lines.append("")
        ab_paired = ablation.get("paired") or {}
        if ab_paired:
            for k, p in ab_paired.items():
                lines.append(
                    f"- **{k}** (N={p.get('n')}): wins={p.get('wins')} losses={p.get('losses')} ties={p.get('ties')} | "
                    f"all-hops diff = {_pct(p.get('all_hops_recall_diff'))} CI={p.get('all_hops_recall_diff_ci95')}"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def render_chart(payload: dict[str, Any], out_path: Path) -> None:
    summaries: dict[str, Any] = payload.get("summaries", {})
    arms = list(summaries.keys())
    groups = ["Overall"] + TOPOLOGIES

    def metric(arm: str, topo: str | None, key: str) -> float:
        s = summaries[arm]
        if topo is None:
            return float(s.get(key) or 0.0)
        return float((s.get("by_topology") or {}).get(topo, {}).get(key) or 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=PALETTE["bg"])
    for ax in axes:
        ax.set_facecolor(PALETTE["bg"])

    for ax, key, title in (
        (axes[0], "strict_accuracy", "Strict Accuracy"),
        (axes[1], "all_hops_recall", "All-Hops Recall"),
    ):
        x = np.arange(len(groups))
        width = 0.8 / max(len(arms), 1)
        for i, arm in enumerate(arms):
            vals = [metric(arm, None if g == "Overall" else g, key) * 100 for g in groups]
            color = ARM_COLORS.get(arm, ARM_COLOR_FALLBACKS[i % len(ARM_COLOR_FALLBACKS)])
            bars = ax.bar(x + (i - (len(arms) - 1) / 2) * width, vals, width,
                          label=arm, color=color, edgecolor="none")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7.5, color=PALETTE["fg"])
        ax.set_xticks(x)
        ax.set_xticklabels(groups, fontsize=9, color=PALETTE["fg"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("%", color=PALETTE["fg"], fontsize=9)
        ax.set_title(title, color=PALETTE["fg"], fontsize=12, pad=10)
        ax.tick_params(colors=PALETTE["mid"])
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(PALETTE["muted"])
        ax.grid(axis="y", color=PALETTE["muted"], alpha=0.3, linewidth=0.6)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(arms), frameon=False,
               fontsize=9, labelcolor=PALETTE["fg"], bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("FilingGraph Benchmark — arm comparison by topology",
                 color=PALETTE["fg"], fontsize=13, y=1.08)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=PALETTE["bg"], bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render eval_results.json into markdown + PNG report")
    parser.add_argument("--in", dest="in_path", default=str(RESULTS_DIR / "eval_results.json"))
    parser.add_argument("--ablation", dest="ablation_path", default="")
    parser.add_argument("--md", dest="md_path", default=str(RESULTS_DIR / "eval_report.md"))
    parser.add_argument("--chart", dest="chart_path", default=str(RESULTS_DIR / "benchmark_chart.png"))
    args = parser.parse_args()

    payload = json.loads(Path(args.in_path).read_text(encoding="utf-8"))
    ablation = None
    if args.ablation_path and Path(args.ablation_path).is_file():
        ablation = json.loads(Path(args.ablation_path).read_text(encoding="utf-8"))

    md_path = Path(args.md_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(payload, ablation=ablation), encoding="utf-8")
    print(f"wrote {md_path}")

    chart_path = Path(args.chart_path)
    render_chart(payload, chart_path)
    print(f"wrote {chart_path}")


if __name__ == "__main__":
    main()
