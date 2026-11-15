"""Small plotting helpers shared by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np


def normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    m = m - m.min()
    return m / (m.max() + 1e-8)


def overlay(ax, img, mask=None, heat=None, title=None, alpha=0.45):
    """Grey image with an optional heat map and/or lung-mask contour."""
    ax.imshow(normalise(img), cmap="gray", vmin=0, vmax=1)
    if heat is not None:
        ax.imshow(normalise(heat), cmap="jet", alpha=alpha, vmin=0, vmax=1)
    if mask is not None:
        ax.contour(np.asarray(mask, dtype=float), levels=[0.5], colors="lime", linewidths=0.8)
    if title:
        ax.set_title(title, fontsize=8)
    ax.axis("off")


AP_COLOR, PA_COLOR = "#2a78d6", "#eb6834"   # categorical slots 1-2, colour-blind safe
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def plot_bias_summary(table, models):
    """Final figure: M2 (view leakage with 95 % CI) and M3 (Normal false positives, AP vs PA).

    `table` is the long table from `evaluate.bootstrap_bias_metrics`; `models` sets the row order.
    """
    v = table.set_index(["model", "metric"])
    ypos = np.arange(len(models))[::-1]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 0.65 * len(models) + 1.5), sharey=True,
                                   gridspec_kw={"wspace": 0.08})

    for y, m in zip(ypos, models):
        r = v.loc[(m, "leakage")]
        ax1.plot([r.ci_low, r.ci_high], [y, y], color=INK_MUTED, lw=2, solid_capstyle="round")
        ax1.plot(r.value, y, "o", ms=9, color=INK, mec="white", mew=2)
        ax1.text(r.ci_high + 0.012, y, f"{r.value:.2f}", va="center", fontsize=9, color=INK)
    ax1.axvline(0.5, color=INK_MUTED, lw=1, ls="--")
    ax1.text(0.505, ypos[0] + 0.55, "ignores the view", fontsize=8, color=INK_MUTED, va="bottom")
    ax1.set(xlim=(0.35, 1.0), ylim=(-0.7, len(models) - 0.1),
            xlabel="AUC of the score for AP vs PA, Normal studies")
    ax1.set_title("M2 · View leakage", loc="left", fontsize=11, color=INK, pad=24)
    ax1.set_yticks(ypos, models)

    h = 0.36
    for y, m in zip(ypos, models):
        ap, pa = v.loc[(m, "fpr_normal_ap")].value, v.loc[(m, "fpr_normal_pa")].value
        ax2.barh(y + h / 2, ap, height=h, color=AP_COLOR, edgecolor="white", linewidth=1.5,
                 label="Normal AP" if y == ypos[0] else None)
        ax2.barh(y - h / 2, pa, height=h, color=PA_COLOR, edgecolor="white", linewidth=1.5,
                 label="Normal PA" if y == ypos[0] else None)
        gap = v.loc[(m, "m3_gap")].value
        ax2.text(max(ap, pa) + 0.6, y, f"gap {gap:+.1f} pp", va="center", fontsize=9, color=INK)
    xmax = max(v.xs("fpr_normal_ap", level="metric").value.max(),
               v.xs("fpr_normal_pa", level="metric").value.max())
    ax2.set(xlim=(0, xmax * 1.35), xlabel="flagged as opacity (%) at 90 % sensitivity")
    ax2.set_title("M3 · False positives among Normal studies", loc="left", fontsize=11, color=INK, pad=24)
    ax2.legend(frameon=False, ncol=2, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0),
               borderaxespad=0, handlelength=1.2)

    for ax in (ax1, ax2):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(INK_MUTED)
        ax.tick_params(colors=INK_MUTED, labelsize=9, left=False)
        ax.xaxis.label.set(color=INK_MUTED, fontsize=9)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    ax1.tick_params(axis="y", colors=INK, labelsize=10)
    return fig


def show_grid(images, masks=None, heats=None, titles=None, ncols=8, size=2.0):
    """Grid of overlays; returns the figure."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(size * ncols, size * nrows))
    for i, ax in enumerate(np.atleast_1d(axes).ravel()):
        if i >= n:
            ax.axis("off")
            continue
        overlay(ax, images[i],
                None if masks is None else masks[i],
                None if heats is None else heats[i],
                None if titles is None else titles[i])
    return fig
