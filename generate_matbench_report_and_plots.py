"""Generate 300-DPI dashboard and MATBENCH_PRISM_REPORT.md directly from results/matbench_prism_summary.json."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "matbench_prism_summary.json"
PLOT_PATH = RES_DIR / "matbench_prism_dashboard.png"
REPORT_PATH = ROOT / "MATBENCH_PRISM_REPORT.md"

TASK_ORDER = [
    "matbench_steels",
    "matbench_expt_gap",
    "matbench_expt_is_metal",
    "matbench_glass",
]

TASK_LABELS = {
    "matbench_steels": ("matbench_steels (N=312)", "MAE (MPa, lower is better)", True),
    "matbench_expt_gap": ("matbench_expt_gap (N=4,604)", "MAE (eV, lower is better)", True),
    "matbench_expt_is_metal": ("matbench_expt_is_metal (N=4,921)", "ROC-AUC (higher is better)", False),
    "matbench_glass": ("matbench_glass (N=5,680)", "ROC-AUC (higher is better)", False),
}


def build_dashboard(summary: dict) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=300)
    fig.suptitle(
        "BW-MAT-PRISM: Official LBNL Matbench v0.1 Composition Suite (5-Fold Nested CV)",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    for ax, tname in zip(axes.flat, TASK_ORDER):
        rec = summary["tasks"][tname]
        title, xlabel, lower_better = TASK_LABELS[tname]
        ref = rec["live_leaderboard_ref"]

        labels = []
        means = []
        stds = []
        colors = []

        # Live leaderboard reference #1 and #2 (stored as [name, val] tuples in JSON)
        l1_name, l1_val = ref["live_1"]
        labels.append(f"Live #1 ({l1_name})")
        means.append(float(l1_val))
        stds.append(0.0)
        colors.append("#4B5563")

        if "live_2" in ref:
            l2_name, l2_val = ref["live_2"]
            labels.append(f"Live #2 ({l2_name})")
            means.append(float(l2_val))
            stds.append(0.0)
            colors.append("#9CA3AF")

        # BW-MAT-PRISM
        labels.append("BW-MAT-PRISM")
        means.append(float(rec["prism_5fold_mean"]))
        stds.append(float(rec["prism_5fold_std"]))
        colors.append("#0F766E")

        # Individual arms (sorted best first)
        arm_items = list(rec["arm_5fold_scores"].items())
        arm_items.sort(key=lambda kv: kv[1]["mean"], reverse=(not lower_better))
        for arm_name, astats in arm_items:
            labels.append(arm_name)
            means.append(float(astats["mean"]))
            stds.append(float(astats["std"]))
            colors.append("#3B82F6")

        y_pos = np.arange(len(labels))
        bars = ax.barh(
            y_pos,
            means,
            xerr=stds,
            color=colors,
            edgecolor="#1F2937",
            linewidth=0.6,
            capsize=2.5,
            error_kw={"elinewidth": 0.9, "ecolor": "#111827"},
            height=0.66,
        )
        ax.invert_yaxis()
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel(xlabel)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)

        # Smart x-limits so value labels never clip
        val_min = min(means)
        val_max = max(m + s for m, s in zip(means, stds))
        if lower_better:
            x_left = 0.0
            x_right = val_max * 1.34
        else:
            x_left = max(0.70, val_min - 0.05)
            x_right = min(1.038, max(1.012, val_max + 0.036))
        ax.set_xlim(x_left, x_right)

        fmt = "{:.2f}" if tname == "matbench_steels" else "{:.4f}"
        pad = (x_right - x_left) * 0.015
        for bar, m, s in zip(bars, means, stds):
            txt = fmt.format(m) if s == 0.0 else f"{fmt.format(m)} +/- {fmt.format(s)}"
            ax.text(
                m + s + pad,
                bar.get_y() + bar.get_height() / 2.0,
                txt,
                va="center",
                ha="left",
                fontsize=7.8,
                color="#111827",
                fontweight="bold" if bar.get_facecolor()[:3] == matplotlib.colors.to_rgb("#0F766E") else "normal",
            )

    fig.text(
        0.5,
        0.012,
        "Zero external DFT lookups | Strictly inside-fold preprocessing & simplex gating | Unmodified matbench v0.1 evaluator",
        ha="center",
        fontsize=8.8,
        color="#374151",
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.945], h_pad=2.2, w_pad=2.4)
    fig.savefig(PLOT_PATH, dpi=300)
    plt.close(fig)
    print(f"Saved dashboard to {PLOT_PATH}")


def fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def build_report(summary: dict) -> None:
    lines: list[str] = []
    lines.append("# BW-MAT-PRISM: Composition-Only Benchmark Report on LBNL Matbench v0.1")
    lines.append("")
    lines.append("**Author:** Theo Coleman (BespokeWorks AI Ltd, https://bespokeworks.ai)")
    lines.append(f"**Generated (UTC):** {summary.get('date_utc', 'N/A')}")
    lines.append(f"**Official Artifact SHA-256 (`results.json.gz`):** `{summary.get('results_json_gz_sha256', 'N/A')}`")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        "BW-MAT-PRISM is a strictly composition-only, zero-leakage ensemble benchmarked on all four "
        "composition-only tasks of the official Lawrence Berkeley National Laboratory (LBNL) Matbench v0.1 suite "
        "(`matbench_steels`, `matbench_expt_gap`, `matbench_expt_is_metal`, and `matbench_glass`) using the "
        "unmodified `matbench.MatbenchBenchmark` 5-fold cross-validation harness."
    )
    lines.append("")
    lines.append(
        "All descriptors are computed deterministically from raw chemical formulas (422 stateless composition, "
        "stoichiometric, valence, elemental, and metallurgical physics features) with zero external DFT lookups, "
        "zero non-commercial foundation model weights, and strictly inside-fold median imputation, scaling, "
        "feature selection, and inner-CV simplex weighting."
    )
    lines.append("")
    lines.append("| Task | Type | N | Metric | BW-MAT-PRISM (5-Fold Mean +/- SD) | Best Single Arm | 5-Seed Shuffled Null (Fold 0) | Live Matbench #1 Ref |")
    lines.append("| :--- | :--- | ---: | :--- | :---: | :---: | :---: | :--- |")

    for tname in TASK_ORDER:
        rec = summary["tasks"][tname]
        is_clf = rec["task_type"] == "classification"
        metric_lbl = "ROC-AUC" if is_clf else ("MAE (MPa)" if tname == "matbench_steels" else "MAE (eV)")
        fmt = "{:.2f}" if tname == "matbench_steels" else "{:.4f}"
        prism_str = f"**{fmt.format(rec['prism_5fold_mean'])} +/- {fmt.format(rec['prism_5fold_std'])}**"
        if is_clf and rec.get("prism_ba_5fold_mean") is not None:
            prism_str += f" (BA {rec['prism_ba_5fold_mean']:.4f})"

        arms = rec["arm_5fold_scores"]
        best_arm = max(arms.items(), key=lambda kv: kv[1]["mean"]) if is_clf else min(arms.items(), key=lambda kv: kv[1]["mean"])
        best_str = f"{best_arm[0]}: {fmt.format(best_arm[1]['mean'])}"
        null_str = fmt.format(rec["op16_shuffled_null_5seed_fold0"])
        ref = rec["live_leaderboard_ref"]
        l1_name, l1_val = ref["live_1"]
        ref_str = f"{l1_name} ({fmt.format(l1_val)})"

        lines.append(
            f"| `{tname}` | {rec['task_type']} | {rec['n_samples']:,} | {metric_lbl} | "
            f"{prism_str} | {best_str} | {null_str} | {ref_str} |"
        )

    lines.append("")
    lines.append("![BW-MAT-PRISM Matbench v0.1 Dashboard](results/matbench_prism_dashboard.png)")
    lines.append("")
    lines.append("## 2. Per-Task Ablations, Simplex Weights, and Paired Wilcoxon Tests")
    lines.append("")

    for tname in TASK_ORDER:
        rec = summary["tasks"][tname]
        is_clf = rec["task_type"] == "classification"
        fmt = "{:.2f}" if tname == "matbench_steels" else "{:.4f}"
        lines.append(f"### `{tname}` (N={rec['n_samples']:,}, {rec['task_type']}, elapsed {rec['elapsed_sec']:.1f}s)")
        lines.append("")
        lines.append(
            f"- **Official Matbench 5-Fold Score:** {fmt.format(rec['prism_5fold_mean'])} +/- {fmt.format(rec['prism_5fold_std'])} "
            f"(per fold: {', '.join(fmt.format(v) for v in rec['prism_per_fold'])})"
        )
        if is_clf and rec.get("prism_ba_5fold_mean") is not None:
            lines.append(f"- **Balanced Accuracy (at p > 0.50):** {rec['prism_ba_5fold_mean']:.4f}")
        lines.append(f"- **Shuffled-Target Null Control (5 seeds, Fold 0):** {fmt.format(rec['op16_shuffled_null_5seed_fold0'])}")
        id_ov = sum(x["id_overlap"] for x in rec["fold_overlaps"])
        f_ov = sum(x["formula_overlap"] for x in rec["fold_overlaps"])
        lines.append(f"- **Fold Integrity:** total train/test index overlap = `{id_ov}`; exact string formula overlap across official splits = `{f_ov}`")
        lines.append("")
        pair_lbl = "Paired Brier Wins / Ties / Losses (PRISM vs Arm)" if is_clf else "Paired Abs-Error Wins / Ties / Losses (PRISM vs Arm)"
        lines.append(f"| Arm | 5-Fold Mean +/- SD | Mean Simplex Weight | {pair_lbl} | Two-Sided Wilcoxon p |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")

        # Compute mean simplex weight per arm
        mean_w = {}
        for a in rec["arms"]:
            mean_w[a] = float(np.mean([fw[a] for fw in rec["fold_simplex_weights"]]))

        for a in rec["arms"]:
            ast = rec["arm_5fold_scores"][a]
            wst = rec["paired_wilcoxon_vs_arms"][a]
            lines.append(
                f"| `{a}` | {fmt.format(ast['mean'])} +/- {fmt.format(ast['std'])} | "
                f"{mean_w[a]:.3f} | {wst['wins']} / {wst['ties']} / {wst['losses']} | {fmt_p(wst['wilcoxon_p_two_sided'])} |"
            )
        lines.append("")

    lines.append("## 3. Leakage Audit, Verification, and Honest Limitations")
    lines.append("")
    lines.append("- **Unmodified Evaluation Harness:** All predictions were recorded directly via `matbench.MatbenchBenchmark` and exported with `mb.to_file('results.json.gz')`.")
    lines.append("- **Strict Classification Probability Compliance:** Continuous probabilities `P(target=True)` in `[0, 1]` are exported for `matbench_expt_is_metal` and `matbench_glass`, verified against the official upstream `scripts/test_submission.py` probability gate.")
    lines.append("- **Zero External DFT Proxies:** No Materials Project DFT band gaps, formation energies, or crystal structures are queried or joined by formula.")
    lines.append("- **Limitations:** BW-MAT-PRISM operates strictly on chemical composition and does not ingest crystal structures, so it does not cover the 9 structure-based Matbench tasks. Where duplicate polymorph compositions exist across official Matbench splits (for example in `matbench_expt_gap` or `matbench_glass`), composition-only models share an inherent Bayes error floor.")

    report_text = "\n".join(lines) + "\n"
    assert "\u2014" not in report_text, "Em dash detected in report!"
    assert "\u2013" not in report_text, "En dash detected in report!"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(f"Saved report to {REPORT_PATH} ({len(report_text)} chars, 0 em/en dashes)")


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing summary JSON: {SUMMARY_PATH}")
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    build_dashboard(summary)
    build_report(summary)


if __name__ == "__main__":
    main()
