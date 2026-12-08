"""Figure writer for the toy demo on synthetic data.

Uses matplotlib (Agg backend) when it is installed. Otherwise it falls back to
a small standard-library PNG renderer, so results/figure.png is always written.
"""

TITLE = "Toy two-level readout on synthetic data (4 parents x 4 leaves)"
STYLES = {1: ("-", "o"), 2: ("--", "s"), 3: (":", "^")}


def _draw_matplotlib(path, alphas, curves, chance):
    """Two black and white panels, about 900 x 450 px at dpi 120."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.75), dpi=120)
    panels = [
        ("unseen_parent", "Unseen leaves, parent readout", "parent accuracy"),
        ("leaf", "Bound leaves, leaf readout", "leaf accuracy"),
    ]
    for ax, (metric, name, ylab) in zip(axes, panels):
        for k in sorted(curves):
            ls, mk = STYLES.get(k, ("-", "x"))
            ax.plot(alphas, curves[k][metric], color="black", linestyle=ls,
                    marker=mk, markersize=4, markerfacecolor="white",
                    label="k = %d bound per parent" % k)
        if metric == "unseen_parent":
            ax.axhline(chance, color="gray", linewidth=0.8, linestyle="-.",
                       label="random guess")
        ax.set_xlabel("shared parent fraction alpha")
        ax.set_ylabel(ylab)
        ax.set_title(name, fontsize=9)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(-0.02, 1.02)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle(TITLE, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_figure(path, alphas, curves, chance):
    """Write the figure and return a short note on which renderer was used."""
    try:
        _draw_matplotlib(path, alphas, curves, chance)
        return "matplotlib"
    except Exception:
        from png_fallback import draw_figure
        draw_figure(path, alphas, curves, chance, TITLE)
        return "built-in PNG writer (matplotlib not available)"
