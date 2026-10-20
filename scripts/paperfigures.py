"""Draw the five figures of the paper from the result tables in ../results.

Usage:  python scripts/paperfigures.py            (writes figures to ./paper_figures)
Fig. 1  DPR output head (diagram)
Fig. 2  experimental pipeline (diagram)
Fig. 3  1-hour MAE relative to persistence, direct vs DPR, both regions
Fig. 4  MAE by horizon, CNN backbone, both regions
Fig. 5  anchor ablation (GRU)
Fig. 6  learned anchor weights vs training autocorrelation
Fig. 7  episode-weighted loss trade-off
Fig. 8  error by pollution level at forecast time
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = {"BTH": ROOT / "results" / "bth", "YRD": ROOT / "results" / "yrd"}
NAMES = {"BTH": "Beijing–Tianjin–Hebei", "YRD": "Yangtze River Delta"}
OUT = Path.cwd() / "paper_figures"
OUT.mkdir(exist_ok=True)
BACKBONES = ["Linear", "CNN", "GRU", "Transformer", "CNN-BiLSTM-Att"]
NONLIN = BACKBONES[1:]
GREY, BLUE, DARK, ORANGE = "#9a9a9a", "#1f6fd1", "#333333", "#c2650a"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)


def box(ax, x, y, w, h, title, lines=(), accent=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#e3eefb" if accent else "white", ec=BLUE if accent else "#888888",
                                lw=1.6 if accent else 1.0))
    n = len(lines)
    ax.text(x, y + 0.13 * n, title, ha="center", va="center", fontsize=8.5, weight="bold")
    for i, t in enumerate(lines):
        ax.text(x, y + 0.13 * n - 0.27 * (i + 1), t, ha="center", va="center", fontsize=7.8, color="#444444")


def arrow(ax, x0, y0, x1, y1, dashed=False):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                                                        ls="--" if dashed else "-", shrinkA=0, shrinkB=0))


def fig1():
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
    box(ax, 1.15, 2.7, 2.2, 0.75, "Last value y(s,t)", ["PM2.5 at hour t"])
    box(ax, 1.15, 0.9, 2.2, 0.75, "Input window X", ["72 h × 14 features"])
    box(ax, 4.15, 2.7, 3.0, 0.95, "Damped anchor", [r"$\mu + \lambda_h\,(y_{s,t} - \mu)$", r"$\lambda_h$ learned; starts at $\rho_h$"], accent=True)
    box(ax, 4.15, 0.9, 3.0, 0.95, r"Backbone $f_\theta$", ["any network with 24 outputs", "output scaled by σ"])
    ax.add_patch(Circle((6.6, 1.8), 0.25, fc="white", ec="#777777")); ax.text(6.6, 1.8, "+", ha="center", va="center", fontsize=13)
    box(ax, 8.6, 1.8, 2.0, 0.95, "Forecast ŷ", ["h = 1, …, 24", "clipped at 0"])
    arrow(ax, 1.15, 1.28, 1.15, 2.32, dashed=True); ax.text(1.25, 1.8, "last row", fontsize=7.5, color="#555555")
    arrow(ax, 2.25, 2.7, 2.65, 2.7); arrow(ax, 2.25, 0.9, 2.65, 0.9)
    ax.plot([5.65, 6.6], [2.7, 2.7], color="#777777", lw=1); arrow(ax, 6.6, 2.7, 6.6, 2.05)
    ax.plot([5.65, 6.6], [0.9, 0.9], color="#777777", lw=1); arrow(ax, 6.6, 0.9, 6.6, 1.55)
    ax.text(5.7, 2.8, "anchor", fontsize=7, color="#555555"); ax.text(5.7, 1.0, "correction", fontsize=7, color="#555555")
    arrow(ax, 6.85, 1.8, 7.6, 1.8)
    save(fig, "fig1_dpr_head")


def fig2():
    fig, ax = plt.subplots(figsize=(7.2, 2.5)); ax.set_xlim(0, 10); ax.set_ylim(0, 3.4); ax.axis("off")
    steps = [("1  Data", ["KnowAir-V2, 2 regions", "20 stations each"], False),
             ("2  Features and splits", ["14 inputs, 72 h windows", "train 2019–21 · test 2023"], False),
             ("3  Anchor init (Alg. 1)", [r"$\mu$, $\sigma$ and $\rho_h$ from", "training data only"], True),
             ("4  Training (Alg. 2)", ["5 backbones × direct / DPR", "3 seeds each"], True),
             ("5  Metrics", ["MAE by horizon and band", "POD, FAR, CSI"], False),
             ("6  Testing (Alg. 3)", ["Wilcoxon over 20 stations", "skill vs persistence"], False)]
    pos = [(1.6, 2.5), (5.0, 2.5), (8.4, 2.5), (8.4, 0.85), (5.0, 0.85), (1.6, 0.85)]
    for (t, l, a), (x, y) in zip(steps, pos):
        box(ax, x, y, 3.1, 1.05, t, l, accent=a)
    arrow(ax, 3.15, 2.5, 3.45, 2.5); arrow(ax, 6.55, 2.5, 6.85, 2.5); arrow(ax, 8.4, 1.97, 8.4, 1.38)
    arrow(ax, 6.85, 0.85, 6.55, 0.85); arrow(ax, 3.45, 0.85, 3.15, 0.85)
    save(fig, "fig2_pipeline")


def summary(reg):
    return pd.read_csv(RES[reg] / "summary.csv").set_index("name")


def fig3():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, reg in zip(axes, RES):
        s = summary(reg); p = s.loc["Persistence", "mae_h1_mean"]
        for i, b in enumerate(BACKBONES):
            d = 100 * (s.loc[f"{b} | Direct", "mae_h1_mean"] / p - 1)
            q = 100 * (s.loc[f"{b} | DPR", "mae_h1_mean"] / p - 1)
            y = len(BACKBONES) - 1 - i
            ax.plot([q, d], [y, y], color=GREY, lw=2, zorder=1)
            ax.scatter([d], [y], color=GREY, s=36, zorder=2, label="Direct" if i == 0 else None)
            ax.scatter([q], [y], color=BLUE, s=36, zorder=3, label="DPR" if i == 0 else None)
            ax.text(d + 1.2, y, f"{d:+.0f}%", va="center", fontsize=7.5, color="#555555")
            ax.text(min(q, 0) - 1.2, y, f"{q:+.0f}%".replace("-", "−"), va="center", ha="right", fontsize=7.5, color=BLUE)
        ax.axvline(0, color=DARK, ls="--", lw=1)
        ax.set_xlim(-10, 38); ax.set_yticks(range(len(BACKBONES))); ax.set_yticklabels(BACKBONES[::-1])
        ax.set_title(NAMES[reg], fontsize=9.5); ax.set_xlabel("1-hour MAE relative to persistence (%)")
        ax.grid(axis="x", alpha=0.3)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(); save(fig, "fig3_one_hour_gap")


def by_horizon(reg, name):
    h = pd.read_csv(RES[reg] / "results_by_horizon.csv")
    return h[h.name == name].groupby("horizon").mae.mean()


def fig4():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, reg in zip(axes, RES):
        ax.axvspan(1, 4, color="#eeeeee", lw=0)
        lines = [("Persistence", DARK, "--", "Persistence"), ("CNN | Direct", GREY, "-", "CNN, direct"),
                 ("CNN | DPR", BLUE, "-", "CNN, DPR")]
        if reg == "YRD":   # the univariate linear baselines were run in YRD
            lines += [("NLinear | Direct", ORANGE, "-.", "NLinear"), ("DLinear | Direct", ORANGE, ":", "DLinear")]
        for name, c, ls, lab in lines:
            m = by_horizon(reg, name); ax.plot(m.index, m.values, color=c, ls=ls, lw=1.8 if "DPR" in name else 1.3, label=lab)
        ax.set_title(NAMES[reg], fontsize=9.5); ax.set_xlabel("Forecast horizon (h)"); ax.set_ylabel("MAE (µg/m³)")
        ax.set_xticks([1, 6, 12, 18, 24]); ax.set_ylim(0, None); ax.grid(alpha=0.3)
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); save(fig, "fig4_mae_by_horizon")


def fig5():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, reg in zip(axes, RES):
        a = pd.read_csv(RES[reg] / "anchor_weights.csv")
        per = np.stack([a[[f"{b} | DPR_seed{s}" for s in range(3)]].mean(axis=1) for b in NONLIN], 1)
        ax.plot(a.horizon, a.training_autocorrelation, color=DARK, ls="--", lw=1.3, label=r"Training autocorrelation $\rho_h$")
        ax.vlines(a.horizon, per.min(1), per.max(1), color=BLUE, alpha=0.4, lw=1.4)
        ax.plot(a.horizon, per.mean(1), color=BLUE, lw=1.8, marker="o", ms=2.5, label=r"Learned $\lambda_h$ (mean of 4 backbones)")
        ax.set_title(NAMES[reg], fontsize=9.5); ax.set_xlabel("Forecast horizon (h)"); ax.set_xticks([1, 6, 12, 18, 24])
        ax.set_ylim(0, 1.05); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Anchor weight"); axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    fig.tight_layout(); save(fig, "fig6_anchor_weights")


def fig5_ablation():
    """Anchor ablation (GRU): % change in MAE relative to the direct GRU."""
    variants = [("GRU | Residual (plain persistence anchor)", "Residual, λ = 1", "#b9b9b9"),
                ("GRU | DPR (anchor fixed, not learned)", "Damped, fixed λ = ρ", "#7fa9e0"),
                ("GRU | DPR", "DPR, learned λ", BLUE)]
    metrics = [("mae_h1_mean", "1 h"), ("mae_h24_mean", "24 h"), ("mae_mean", "1–24 h mean")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    w = 0.26
    for ax, reg in zip(axes, RES):
        s = summary(reg)
        for j, (name, lab, c) in enumerate(variants):
            vals = [100 * (s.loc[name, m] / s.loc["GRU | Direct", m] - 1) for m, _ in metrics]
            xs = np.arange(len(metrics)) + (j - 1) * w
            ax.bar(xs, vals, w * 0.92, color=c, label=lab)
            for x, v in zip(xs, vals):
                t = f"{v:+.1f}".replace("-", "−")
                if v < -5:   # long bars: label inside, vertical
                    ax.text(x, v + 0.5, t, ha="center", va="bottom", rotation=90, fontsize=6.5, color="white")
                else:
                    ax.text(x, v - 0.25 if v < 0 else v + 0.2, t, ha="center", va="top" if v < 0 else "bottom", fontsize=6.5)
        ax.axhline(0, color=DARK, lw=0.8)
        ax.set_xticks(range(len(metrics))); ax.set_xticklabels([l for _, l in metrics])
        ax.set_title(NAMES[reg], fontsize=9.5); ax.grid(axis="y", alpha=0.3); ax.set_ylim(-17, 2.5)
    axes[0].set_ylabel("Change in MAE vs. direct GRU (%)")
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout(); save(fig, "fig5_anchor_ablation")


def fig7_episode_weighting():
    """Episode-weighted loss (GRU DPR + NB): accuracy vs detection as alpha grows."""
    names = ["GRU | DPR + NB"] + [f"GRU | DPR + NB, EW (alpha={a})" for a in ("0.5", "1", "2")]
    alphas = [0, 0.5, 1, 2]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for reg, ls in (("BTH", "-"), ("YRD", "--")):
        s = summary(reg)
        cols = (("mae_mean", DARK, "all hours"), ("mae_origin_>150_mean", ORANGE, "origin ≥ 150 µg/m³"))
        for col, c, lab in (cols if reg == "BTH" else cols[:1]):   # YRD has too few hours >= 150 for a stable estimate
            base = s.loc[names[0], col]
            ax.plot(alphas, [100 * (s.loc[n, col] / base - 1) for n in names], color=c, ls=ls, marker="o", ms=3.5,
                    label=f"{reg}, {lab}")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_xlabel("Episode weight α"); ax.set_ylabel("Change in MAE vs. α = 0 (%)"); ax.set_xticks(alphas)
    ax.set_title("(a) Error", fontsize=9.5); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=6.8)
    ax = axes[1]; s = summary("BTH")
    for col, c, mk, lab in (("pod_150_mean", BLUE, "o", "POD"), ("far_150_mean", "#c0392b", "s", "FAR"),
                            ("csi_150_mean", DARK, "^", "CSI")):
        ax.plot(alphas, [s.loc[n, col] for n in names], color=c, marker=mk, ms=4, label=lab)
    ax.set_xlabel("Episode weight α"); ax.set_ylabel("Score at 150 µg/m³"); ax.set_xticks(alphas); ax.set_ylim(0, 0.55)
    ax.set_title("(b) Warning scores, BTH", fontsize=9.5); ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); save(fig, "fig7_episode_weighting")


def fig8_by_level():
    """MAE (1-24 h) by PM2.5 band at forecast time."""
    bands = ["0-35", "35-75", "75-115", "115-150", ">150"]
    labels = ["0–35", "35–75", "75–115", "115–150", "≥150"]
    models = [("Persistence", "Persistence", DARK), ("CNN | Direct", "CNN, direct", GREY), ("CNN | DPR", "CNN, DPR", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    w = 0.27
    for ax, reg in zip(axes, RES):
        s = summary(reg)
        for j, (name, lab, c) in enumerate(models):
            ax.bar(np.arange(5) + (j - 1) * w, [s.loc[name, f"mae_origin_{b}_mean"] for b in bands], w * 0.92, color=c, label=lab)
        ax.set_xticks(range(5)); ax.set_xticklabels(labels); ax.set_xlabel("PM2.5 at forecast time (µg/m³)")
        ax.set_title(NAMES[reg], fontsize=9.5); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("MAE, 1–24 h (µg/m³)"); axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); save(fig, "fig8_error_by_level")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5_ablation, fig5, fig7_episode_weighting, fig8_by_level):
        f()
    print("Figures written to", OUT)
