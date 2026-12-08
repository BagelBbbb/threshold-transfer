"""Repeated-split risk-difference distributions (one panel per signal x transfer direction)."""

import numpy as np

DOT = "#2a6fdb"
INK = "#1f2328"
MUTED = "#8b949e"


def plot_risk_diffs(repeats: list, primary: dict, path=None, title_prefix: str = ""):
    """Returns the figure; also saves it when ``path`` is given."""
    import matplotlib.pyplot as plt

    signals = list(primary)
    directions = list(primary[signals[0]]["transfer"])
    fig, axes = plt.subplots(len(signals), len(directions), figsize=(10, 5.5), sharex=True, squeeze=False)
    rng = np.random.default_rng(0)  # jitter only
    for i, sig in enumerate(signals):
        for j, d in enumerate(directions):
            ax = axes[i][j]
            vals = [r["result"][sig]["transfer"][d].get("risk_diff_pp") for r in repeats]
            vals = np.array([v for v in vals if v is not None], dtype=float)
            ax.axvline(0, color=MUTED, lw=1)
            if len(vals):
                ax.scatter(vals, rng.uniform(-0.25, 0.25, len(vals)), s=36, color=DOT, alpha=0.75,
                           edgecolor="white", linewidth=1, label=f"repeated splits (n={len(vals)} defined)")
            p = primary[sig]["transfer"][d].get("risk_diff_pp")
            if p is not None:
                ax.scatter([p], [0], s=140, marker="D", color=INK, edgecolor="white", linewidth=1.5, zorder=3,
                           label=f"primary split: {p:+.1f} pp")
            ax.set_yticks([])
            ax.set_ylim(-0.6, 0.6)
            ax.set_title(f"{sig}  |  {d}", fontsize=10, color=INK)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="upper left", fontsize=8, frameon=False)
            else:
                ax.text(0.5, 0.5, "no defined risk differences", transform=ax.transAxes, ha="center", color=MUTED)
            if i == len(signals) - 1:
                ax.set_xlabel("transferred − local risk (percentage points)", color=INK)
    n_cal = next(iter(primary[signals[0]]["calibration_selection"].values()))["n_questions"]
    n_test = next((c["local"]["n_questions"] for c in primary[signals[0]]["transfer"].values() if c.get("available")), None)
    sizes = f"{n_cal}/{n_test}" if n_test else f"{n_cal}-question calibration"
    fig.suptitle(f"{title_prefix}Risk difference on the target test set across repeated {sizes} splits", fontsize=11, color=INK)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    plt.close(fig)
    return fig
