"""Regenerate all four data-driven paper figures directly from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)


def fig_scaling() -> None:
    d = json.loads((RES / "scaling_bench.json").read_text(encoding="utf-8"))
    hor, pop = d["horizon_scaling"], d["population_scaling"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15))

    Ts = [r["T"] for r in hor]
    ax1.plot(Ts, [r["fwd_ms"] for r in hor], "o-", color="#2980b9", lw=1.8, ms=5, label="Forward pass (ms)")
    ax1.plot(Ts, [r["vg_ms"] for r in hor], "s-", color="#c0392b", lw=1.8, ms=5, label="Value + grad (ms)")
    ax1.set_xlabel("Simulation horizon T (quarters)", fontsize=8.2)
    ax1.set_ylabel("Compiled runtime (ms)", fontsize=8.2)
    ax1.set_title("A. Horizon scaling (38,219 agents)", fontsize=8.8, fontweight="bold", pad=6)
    ax1.set_xticks(Ts)
    ax1.tick_params(labelsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    ax1b = ax1.twinx()
    ax1b.plot(Ts, [r["peak_gb"] for r in hor], "^--", color="#27ae60", lw=1.3, ms=4.5, label="Peak GPU memory (GB)")
    ax1b.set_ylabel("Peak GPU memory (GB)", fontsize=8.0, color="#27ae60")
    ax1b.set_ylim(0, 9.0)
    ax1b.tick_params(axis="y", labelsize=7.5, colors="#27ae60")
    ax1b.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=7.0)

    ags = [r["agents"] / 1000.0 for r in pop]
    g_p = [r["vg_ms"] for r in pop]
    rat = [r["ratio"] for r in pop]
    ax2.plot(ags, [r["fwd_ms"] for r in pop], "o-", color="#2980b9", lw=1.8, ms=5, label="Forward pass (ms)")
    ax2.plot(ags, g_p, "s-", color="#c0392b", lw=1.8, ms=5, label="Value + grad (ms)")
    for idx, (x, y, r) in enumerate(zip(ags, g_p, rat)):
        if idx in (0, 2, 5):
            dx = 10 if idx == 0 else (-6 if idx == 5 else 0)
            ax2.annotate(f"{r:.2f}x", (x, y), textcoords="offset points", xytext=(dx, 6),
                         ha="center", fontsize=7.0, color="#c0392b", fontweight="bold")
    ax2.axvline(38.219, color="#7f8c8d", linestyle=":", lw=1.0)
    ax2.text(43, 6.2, "France\n(38.2k)", fontsize=6.8, color="#555555")
    ax2.set_xscale("log")
    ax2.minorticks_off()
    ax2.set_xticks(ags)
    ax2.set_xticklabels([f"{a:.0f}k" if a >= 10 else f"{a:.1f}k" for a in ags], fontsize=7.2)
    ax2.set_xlabel("Total agents (log scale)", fontsize=8.2)
    ax2.set_ylabel("Compiled runtime (ms)", fontsize=8.2)
    ax2.set_ylim(0, 44)
    ax2.set_title("B. Population scaling (T = 4 quarters)", fontsize=8.8, fontweight="bold", pad=6)
    ax2.tick_params(axis="y", labelsize=7.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", frameon=False, fontsize=7.2)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / "sim_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_conformal() -> None:
    d = json.loads((RES / "france_policy_suite.json").read_text(encoding="utf-8"))
    conf = d["conformal_bands"]
    g, c = conf["gdp"], conf["cons"]
    groups = ["Real GDP growth\n(27 quarters)", "Real consumption, Q1-Q4\n(27 quarters)", "Combined\n(54 quarters)"]
    raw_v = [g["raw_cov_pct"], c["raw_cov_pct"], 0.5 * (g["raw_cov_pct"] + c["raw_cov_pct"])]
    sc_v = [g["split_cov_pct"], c["split_cov_pct"], 0.5 * (g["split_cov_pct"] + c["split_cov_pct"])]
    cqr_v = [g["cqr_cov_pct"], c["cqr_cov_pct"], 0.5 * (g["cqr_cov_pct"] + c["cqr_cov_pct"])]

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x, w = np.arange(len(groups)), 0.25
    b1 = ax.bar(x - w, raw_v, w, label="Raw 33-start ensemble (90% nominal)", color="#7f8c8d")
    b2 = ax.bar(x, sc_v, w, label="Split-conformal 90% band", color="#2980b9")
    b3 = ax.bar(x + w, cqr_v, w, label="Conformalized quantile regression (CQR)", color="#27ae60")
    ax.axhline(90.0, color="#c0392b", linestyle="--", lw=1.2, label="Nominal 90% target", zorder=4)
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            if h > 60:
                ax.text(b.get_x() + b.get_width() / 2, h - 5.5, f"{h:.1f}%", ha="center", va="top",
                        fontsize=7.8, fontweight="bold", color="white", zorder=5)
            else:
                ax.text(b.get_x() + b.get_width() / 2, h + 2.5, f"{h:.1f}%", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#2c3e50", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylabel("Out-of-sample coverage (%)", fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_title("France out-of-sample 90% band coverage (2016Q1-2019Q4, calibrated on 2012Q1-2015Q4)", fontsize=8.8, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=7.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "sim_conformal_france.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_stress() -> None:
    d = json.loads((RES / "stress_2019Q4.json").read_text(encoding="utf-8"))
    ex = d["exact_emp"]
    names = ["Agriculture", "Mining", "Manufacturing", "Energy", "Water", "Construction",
             "Trade", "Transport", "Accommodation", "Information", "Finance", "Real estate",
             "Professional", "Administrative", "Public admin.", "Education", "Health", "Arts, other"]
    shares = np.array(ex["emp_weights"], dtype=float)
    shocks_pp = np.array(ex["opt_pattern"], dtype=float) * 100.0
    unif_pp = float(ex["uniform_rate"]) * 100.0
    order = np.argsort(-shares)

    fig, ax1 = plt.subplots(figsize=(7.2, 3.3))
    x = np.arange(len(names))
    ax1.bar(x, shocks_pp[order], color="#c0392b", width=0.72, label="gradient optimum")
    ax1.axhline(unif_pp, color="#2980b9", linestyle="--", lw=1.1, label="uniform shock")
    ax1.set_ylabel("added separation rate, quarters 1-4\n(percentage points)", fontsize=7.5)
    ax1.set_ylim(0, 9.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([names[i] for i in order], rotation=38, ha="right", fontsize=6.8)
    ax1.tick_params(axis="y", labelsize=7.2)

    ax2 = ax1.twinx()
    ax2.scatter(x, shares[order], color="#1f2d3d", s=14, zorder=5, label="employment share (right axis)")
    ax2.set_ylabel("employment share at the opening", fontsize=7.5)
    ax2.set_ylim(0, 0.16)
    ax2.tick_params(axis="y", labelsize=7.2)
    ax1.set_title("Optimal pattern, industries by employment (2019Q4, DABS exact floor)", fontsize=8.4, pad=6)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=3, frameon=False, fontsize=7.2)
    fig.tight_layout()
    fig.savefig(FIG / "sim_stress.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_policy() -> None:
    d = json.loads((RES / "france_policy_suite.json").read_text(encoding="utf-8"))
    pol = d["optimal_policy"]
    labels = ["No\npolicy", "Naive 5pp\ntax cut", "Flat -200\nbps cut", "Gradient\noptimal"]
    keys = ["no_policy", "naive_tax_cut", "naive_rate_cut", "optimal"]
    colors = ["#7f8c8d", "#d35400", "#2980b9", "#16a085"]

    losses = [pol[k]["total_loss"] for k in keys]
    debts = [pol[k]["excess_debt_q12_pp"] for k in keys]
    gdps = [pol[k]["gdp_q12_pct"] for k in keys]

    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7))
    x = np.arange(4)
    for ax, vals, title, fmt, ylim in [
        (axes[0], losses, "Total policy loss\n(lower is better)", "{:.1f}", (0, 145)),
        (axes[1], debts, "Excess public debt, Q12\n(pp of GDP)", "+{:.2f} pp", (0, 17.5)),
        (axes[2], gdps, "Real GDP gap, Q12\n(per cent)", "{:.2f}%", (-3.8, 0.3)),
    ]:
        bars = ax.bar(x, vals, color=colors, width=0.62)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.8)
        ax.set_title(title, fontsize=7.8, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.tick_params(axis="y", labelsize=7.0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for b, v in zip(bars, vals):
            y = v + (ylim[1] - ylim[0]) * 0.03 if v >= 0 else v - (ylim[1] - ylim[0]) * 0.08
            ax.text(b.get_x() + b.get_width() / 2, y, fmt.format(v), ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    fig.suptitle(f"Differentiable optimal monetary policy under a severe French downturn (solved in {pol['opt_wall_s']:.2f} s on one GH200 GPU)", fontsize=8.0, y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "sim_policy_france.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_scaling()
    fig_conformal()
    fig_stress()
    fig_policy()
    print("Regenerated all 4 figures in", FIG)


if __name__ == "__main__":
    main()
