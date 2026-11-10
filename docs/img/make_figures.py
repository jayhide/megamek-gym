"""Regenerate the README result figure (light + dark variants).

    poetry run python docs/img/make_figures.py

Numbers are the 3-seed means +/- SD of greedy win % (2,000 seeded episodes per
checkpoint) from docs/experiments/2026-11-09-reply-woodland.md and
docs/experiments/2026-11-10-enemy-reach-channels.md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent

ROWS = ["No opponent information\n(baseline)",
        "Enemy reachable set\n(rules-derived, any opponent)",
        "Opponent's actual reply\n(privileged oracle: ceiling)"]
PANELS = [
    ("Preta vs Hunchback", [(39.0, 3.1), (42.7, 1.2), (54.8, 1.2)]),
    ("Trebuchet mirror", [(78.8, 0.7), (81.2, 1.9), (81.2, 1.3)]),
]
THEMES = {
    "light": dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", muted="#898781",
                  grid="#e1e0d9", bars=["#898781", "#2a78d6", "#eb6834"]),
    "dark": dict(surface="#1a1a19", text="#f0efec", text2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", bars=["#898781", "#3987e5", "#d95926"]),
}


def draw(name: str, t: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True, facecolor=t["surface"])
    for ax, (title, vals) in zip(axes, PANELS):
        ax.set_facecolor(t["surface"])
        y = [2, 1, 0]
        means = [v[0] for v in vals]
        sds = [v[1] for v in vals]
        ax.barh(y, means, height=0.42, color=t["bars"], zorder=2)
        ax.errorbar(means, y, xerr=sds, fmt="none", ecolor=t["text"], elinewidth=1.2,
                    capsize=3, zorder=3)
        for yi, m, s in zip(y, means, sds):
            ax.text(m + s + 2, yi, f"{m:.1f} ± {s:.1f}", va="center", ha="left",
                    fontsize=10, color=t["text"])
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, 2.6)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(y)
        ax.set_yticklabels(ROWS, fontsize=10, color=t["text"])
        ax.tick_params(axis="x", colors=t["muted"], labelsize=9, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, fontsize=11, color=t["text"], loc="left", fontweight="bold")
        ax.set_xlabel("Greedy win % vs Princess (3 seeds, mean ± SD)", fontsize=9,
                      color=t["text2"])
    fig.tight_layout(w_pad=2.5)
    fig.savefig(OUT / f"opponent_info_{name}.png", dpi=160, facecolor=t["surface"])
    plt.close(fig)


if __name__ == "__main__":
    for name, theme in THEMES.items():
        draw(name, theme)
