"""Spider (radar) charts as small multiples: one panel per technique.

Why small multiples: 15 overlapping polygons on one radar are unreadable, and
past ~3 colors overlapping shapes can't be told apart reliably (including by
color-blind readers). So each panel shows ONE technique in the series color,
over a neutral gray dashed "reference" polygon (e.g. the median of all
techniques) for context. Every axis is scaled to 0-1 where the outer ring is
better, so a bigger shape = better on that axis.

Renders a light and a dark PNG so the README can pick one with <picture>.
"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Palette roles (categorical slot 1 + neutrals), light and dark steps.
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#e3e3e3",
                  series="#257de0", reference="#8c8c8c"),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#3a3a3a",
                 series="#338ced", reference="#8c8c8c"),
}


def _closed(values):
    return list(values) + [values[0]]


def radar_grid(panels, axes, out_path, title, subtitle="", reference=None,
               reference_label="median", theme="light", ncols=4, watermark=None):
    """panels: list of (panel_title, [v0..vk] in 0..1, or None for 'no data').
    axes: list of k axis labels. reference: optional [v0..vk] drawn in gray on every panel."""
    t = THEMES[theme]
    k = len(axes)
    angles = [2 * math.pi * i / k for i in range(k)]
    nrows = math.ceil(len(panels) / ncols)
    fig, grid = plt.subplots(nrows, ncols, subplot_kw={"polar": True},
                             figsize=(3.4 * ncols, 3.5 * nrows + 0.9), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    flat = list(grid.flat) if hasattr(grid, "flat") else [grid]

    for ax, (name, values) in zip(flat, panels):
        ax.set_facecolor(t["surface"])
        ax.set_theta_offset(math.pi / 2)            # first axis points up
        ax.set_theta_direction(-1)                  # clockwise
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels([])                      # rings are for reading shape, not values
        ax.set_xticks(angles)
        # two-line labels ("Preference\nreward") keep neighbouring panels from colliding
        ax.set_xticklabels([a.replace(" ", "\n", 1) if len(a) > 10 else a for a in axes],
                           fontsize=7, color=t["text2"])
        ax.tick_params(axis="x", pad=7)            # keep labels clear of the outer ring
        for label, a in zip(ax.get_xticklabels(), angles):
            x = math.sin(a)                         # clockwise from the top: x > 0 is the right side
            label.set_horizontalalignment("left" if x > 0.1 else "right" if x < -0.1 else "center")
        ax.grid(color=t["grid"], linewidth=0.8)
        ax.spines["polar"].set_color(t["grid"])
        ax.set_title(name, fontsize=10, color=t["text"], pad=14, fontweight="bold")
        if reference is not None:
            ax.plot(_closed(angles), _closed(reference), color=t["reference"], linewidth=1.5,
                    linestyle=(0, (4, 3)), zorder=2)
        if values is None:
            ax.text(0, 0, "no results yet", ha="center", va="center", fontsize=8, color=t["text2"],
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=t["surface"], edgecolor="none"), zorder=5)
            continue
        ax.fill(_closed(angles), _closed(values), color=t["series"], alpha=0.18, zorder=3)
        ax.plot(_closed(angles), _closed(values), color=t["series"], linewidth=2, zorder=4,
                marker="o", markersize=4, markeredgecolor=t["surface"], markeredgewidth=1)

    for ax in flat[len(panels):]:
        ax.set_visible(False)

    # one legend for the whole figure: identity never rests on color alone
    handles = [plt.Line2D([], [], color=t["series"], linewidth=2, marker="o", markersize=4, label="technique")]
    if reference is not None:
        handles.append(plt.Line2D([], [], color=t["reference"], linewidth=1.5, linestyle=(0, (4, 3)),
                                  label=reference_label))
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=9, labelcolor=t["text"])
    fig.text(0.01, 0.995, title, ha="left", va="top", fontsize=14, color=t["text"], fontweight="bold")
    if subtitle:
        fig.text(0.01, 0.995 - 0.32 / (3.5 * nrows + 0.9), subtitle, ha="left", va="top",
                 fontsize=9, color=t["text2"])
    if watermark:                                   # e.g. 'DUMMY DATA': can't be mistaken for results
        fig.text(0.5, 0.5, watermark, ha="center", va="center", rotation=30, fontsize=90,
                 color=t["text"], alpha=0.07, fontweight="bold", zorder=10)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.9 / (3.5 * nrows + 0.9)))
    fig.savefig(out_path, facecolor=t["surface"])
    plt.close(fig)


def render_both(stem, **kw):
    """Writes <stem>.png (light) and <stem>-dark.png."""
    radar_grid(out_path=f"{stem}.png", theme="light", **kw)
    radar_grid(out_path=f"{stem}-dark.png", theme="dark", **kw)


def median(rows):
    """Per-axis median across panels that have data."""
    cols = list(zip(*[v for v in rows if v is not None]))
    out = []
    for c in cols:
        s = sorted(c)
        n = len(s)
        out.append(s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))
    return out


def markdown_table(panels, axes, raw=None):
    """Table view of the same numbers (accessible, and greppable in the README)."""
    head = "| Technique | " + " | ".join(axes) + " |\n|---|" + "---|" * len(axes) + "\n"
    rows = []
    for i, (name, values) in enumerate(panels):
        cells = raw[i] if raw else (["n/a"] * len(axes) if values is None else [f"{v:.2f}" for v in values])
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return head + "\n".join(rows) + "\n"
