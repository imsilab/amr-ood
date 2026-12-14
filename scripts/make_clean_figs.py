r"""Main-paper figures for AMR-OOD, drawn from the canonical numbers.

Every value plotted here comes from ``scripts/paper_numbers.py``, which is also
the source of the numbers quoted in the main text and the supplement, so figure
and text cannot disagree. Figures are authored at final print size for a
two-column AAAI page (\textwidth = 7.0 in, \columnwidth = 3.32 in).

Outputs (to the paper tree's figures/ when present, else <root>/figures/;
set AMROOD_FIGDIR to choose):
  fig_structural.png       -- (a) structural penalty, (b)/(c) encoder x objective
  fig_temporal_decomp.png  -- (a) severity, (b) prevalence, (c) weighted diagnostic
  fig_tail.png             -- the tail trade-off, single column

Usage:  python scripts/make_clean_figs.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _figstyle import (  # noqa: E402
    plt, C, INK, INK2, MUTED, GRID, BASE, SURFACE, DIVERGE, clean, cell, panel,
)
import paper_numbers as P  # noqa: E402

# Write into the paper source tree when one is present, otherwise into
# <root>/figures. AMROOD_FIGDIR overrides both.
def _figdir():
    override = os.environ.get("AMROOD_FIGDIR")
    if override:
        return override
    paper = sorted(glob.glob(os.path.join(P.ROOT, "amr_ood", "star_*", "figures")))
    return paper[0] if paper else os.path.join(P.ROOT, "figures")


FIGDIR = _figdir()
TEXTWIDTH, COLWIDTH = 7.0, 3.32
CUTOFFS = P.CUTOFFS
MODELS = ["gcn", "gin", "mpnn", "gat", "attentivefp", "gatedgcn", "mlp"]
SPLIT_TICK = {"cold_drug": "cold-drug", "scaffold_cold": "cold-scaffold",
              "local_edit_cold": "local-edit"}
SPLIT_COLOR = {"cold_drug": "#0072B2", "scaffold_cold": "#009E73",
               "local_edit_cold": "#E69F00"}
ENC_LABEL = {"gcn": "GCN", "gin": "GIN", "mpnn": "MPNN", "gat": "GAT",
             "attentivefp": "AttentiveFP", "gatedgcn": "GatedGCN",
             "mlp": "MLP"}
NICE_LOSS = {"class_balanced": "class-bal.", "group_dro": "group DRO",
             "irm": "IRM", "vrex": "V-REx", "coral": "CORAL",
             "edit_aware": "edit-aware", "graph_laplacian": "graph-Lap.",
             "lipschitz": "Lipschitz", "edit_effect": "edit-effect",
             "focal": "focal", "spectral_decoupling": "spec.-dec.",
             "drug_mixup": "drug-mixup", "contrastive_drug": "contrastive"}


def save(fig, stem: str) -> None:
    """Write the figure as vector PDF (what LaTeX embeds) and PNG (for preview).

    pdflatex prefers the .pdf when \includegraphics is given a stem, so the
    figure stays sharp at any zoom instead of being a raster at a fixed dpi.
    """
    for ext in ("pdf", "png"):
        out = os.path.join(FIGDIR, f"{stem}.{ext}")
        fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
        print("wrote", out)
    plt.close(fig)



PANEL_BG = "#eef1f5"   # tinted plot area, white gridlines on top of it


def framed(ax):
    """Tinted, boxed plot panel with white gridlines (reference-figure style)."""
    ax.set_facecolor(PANEL_BG)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color(BASE)
    ax.grid(axis="y", color=SURFACE, linewidth=0.9, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2.4)


def lined(ax):
    """White plot panel with a light grid on both axes, for line charts."""
    ax.set_facecolor("#ffffff")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_color(BASE)
    ax.grid(True, color=GRID, linewidth=0.5, linestyle="-", alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=2.4)


def heatmap(ax, M, rows, cols, vmax, tag, fontsize=5.6, cmap=DIVERGE):
    im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=52, ha="right", fontsize=6.0,
                       rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=6.3)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if np.isnan(v):
                continue
            ink = "#ffffff" if abs(v) > vmax * 0.62 else INK
            ax.text(j, i, f"{v * 100:+.1f}", ha="center", va="center",
                    fontsize=fontsize, color=ink)
    ax.set_xticks(np.arange(-.5, M.shape[1], 1), minor=True)
    ax.set_yticks(np.arange(-.5, M.shape[0], 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.1)
    ax.tick_params(which="minor", length=0)
    cell(ax)
    panel(ax, tag)
    return im


# =====================================================================
# Figure 1 : the structural penalty, and the pairings that reduce it
# =====================================================================
def figure_structural() -> None:
    sg = P.OUT["structural_delta_grid"]
    pe = P.OUT["structural_per_encoder"]
    grid = lambda m, l, r: sg[m].get(l, {}).get(r, np.nan)

    # One column order for all three regimes -- the cold-drug ranking -- so the
    # grids can be read against each other rather than each against itself.
    order = sorted(P.ROBUST, key=lambda l: -np.nanmean(
        [grid(m, l, "cold-drug") for m in MODELS]))

    fig = plt.figure(figsize=(TEXTWIDTH, 3.28))
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.29,
                          left=0.078, right=0.938, bottom=0.095, top=0.950)

    # ---- (a) ERM level per encoder, all seven, grouped by regime ----------
    axA = fig.add_subplot(gs[0, 0])
    framed(axA)
    panel(axA, "(a) ERM by encoder")
    morder = sorted(MODELS, key=lambda m: -np.mean([pe[m][s] for s in P.REGIMES]))
    xs = np.arange(len(morder))
    w = 0.26
    for k, sp in enumerate(P.REGIMES):
        axA.bar(xs + (k - 1) * w, [pe[m][sp] for m in morder], w * 0.92,
                color=SPLIT_COLOR[sp], label=SPLIT_TICK[sp], zorder=3)
    axA.set_ylim(0.50, 0.905)
    axA.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    axA.set_xlim(-0.60, len(morder) - 0.40)
    axA.set_xticks(xs)
    axA.set_xticklabels([ENC_LABEL[m] for m in morder], fontsize=5.6)
    axA.set_ylabel("test AUROC", labelpad=2)
    # legend under the panel, one row, so it never sits over a bar
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.145), ncol=3,
               fontsize=6.4, frameon=False, handlelength=1.1,
               handletextpad=0.45, columnspacing=1.5, borderaxespad=0.0)

    # ---- (b,c,d) objective vs same-encoder ERM, one panel per regime ------
    slots = [(gs[0, 1], "cold-drug", "(b) cold-drug"),
             (gs[1, 0], "cold-scaffold", "(c) cold-scaffold"),
             (gs[1, 1], "local-edit", "(d) local-edit")]
    for slot, regime, tag in slots:
        ax = fig.add_subplot(slot)
        M = np.array([[grid(m, l, regime) for l in order] for m in MODELS])
        im = heatmap(ax, M, [ENC_LABEL[m] for m in MODELS],
                     [NICE_LOSS[l] for l in order], 0.045, tag, fontsize=4.6,
                     cmap=DIVERGE.reversed())
        ax.set_xticklabels([NICE_LOSS[l] for l in order], rotation=38,
                           ha="right", rotation_mode="anchor", fontsize=5.2)
        ax.tick_params(axis="y", labelsize=5.2)

    for ax in fig.axes:
        ax.title.set_fontsize(7.2)

    cb = fig.colorbar(im, ax=fig.axes[1:], fraction=0.013, pad=0.010, aspect=34)
    cb.set_ticks([-0.04, -0.02, 0, 0.02, 0.04])
    cb.set_ticklabels(["−4", "−2", "0", "+2", "+4"])
    cb.ax.tick_params(labelsize=6.0, length=0, pad=1.6)
    cb.set_label(r"$\Delta$AUROC ($\times100$)", fontsize=6.2, labelpad=3)
    cb.outline.set_visible(False)

    save(fig, "fig_structural")


# =====================================================================
# Appendix figure : the same grid on the other two structural regimes
# =====================================================================
def figure_grids_supp() -> None:
    """Cold-scaffold and local-edit grids, in Fig. 1b's column order so the
    three regimes can be read against each other."""
    sg = P.OUT["structural_delta_grid"]
    grid = lambda m, l, r: sg[m].get(l, {}).get(r, np.nan)

    # column order is Fig. 1b's: cold-drug mean, best first
    order = sorted(P.ROBUST, key=lambda l: -np.nanmean(
        [grid(m, l, "cold-drug") for m in MODELS]))

    fig = plt.figure(figsize=(TEXTWIDTH, 2.34))
    gs = fig.add_gridspec(1, 2, wspace=0.20, left=0.075, right=0.945,
                          bottom=0.245, top=0.855)
    for i, (regime, tag) in enumerate([("cold-scaffold", "(a) cold-scaffold"),
                                       ("local-edit", "(b) local-edit")]):
        ax = fig.add_subplot(gs[0, i])
        M = np.array([[grid(m, l, regime) for l in order] for m in MODELS])
        im = heatmap(ax, M, [m.upper() for m in MODELS],
                     [NICE_LOSS[l] for l in order], 0.045, tag, fontsize=5.0,
                     cmap=DIVERGE.reversed())
        ax.set_xticklabels([NICE_LOSS[l] for l in order], rotation=34,
                           ha="right", rotation_mode="anchor", fontsize=5.6)
        ax.tick_params(axis="y", labelsize=5.4)
        ax.title.set_fontsize(7.2)
        if i == 1:
            cb = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.012, aspect=14)
            cb.set_ticks([-0.04, -0.02, 0, 0.02, 0.04])
            cb.set_ticklabels(["−4", "−2", "0", "+2", "+4"])
            cb.ax.tick_params(labelsize=6.0, length=0, pad=1.6)
            cb.set_label(r"$\Delta$AUROC ($\times100$)", fontsize=6.2, labelpad=3)
            cb.outline.set_visible(False)

    save(fig, "figS_grids")


# =====================================================================
# Appendix figure : what each test's composition lets it resolve
# =====================================================================
def figure_composition_supp() -> None:
    """cold-drug is all-unseen, the temporal test is 1.8% unseen. Scoring the
    same 91 encoder x objective pairings on both shows what that buys: the
    pooled temporal change is the seen change, and the unseen subgroup is
    neither predicted by it nor reproducible enough to rank on."""
    c = P.OUT["composition"]
    d = {k: np.array([p[k] for p in c["pairs"]])
         for k in ("struct", "pooled", "seen", "unseen")}

    fig = plt.figure(figsize=(TEXTWIDTH, 1.92))
    gs = fig.add_gridspec(1, 4, wspace=0.42, left=0.055, right=0.988,
                          bottom=0.235, top=0.860)

    def scat(ax, x, y, xl, yl, tag, note, diag):
        lined(ax)
        panel(ax, tag)
        ax.title.set_fontsize(7.0)
        if diag:                       # equal axes make agreement readable
            lo = min(x.min(), y.min()) - 0.006
            hi = max(x.max(), y.max()) + 0.006
            ax.plot([lo, hi], [lo, hi], lw=0.7, color=MUTED, alpha=0.8, zorder=2)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
        ax.scatter(x, y, s=6, color=C["blue"], alpha=0.75, lw=0, zorder=3)
        ax.set_xlabel(xl, labelpad=1.5, fontsize=6.2)
        ax.set_ylabel(yl, labelpad=2, fontsize=6.2)
        ax.tick_params(labelsize=5.6)
        ax.text(0.04, 0.955, note, transform=ax.transAxes, fontsize=6.0,
                color=INK, va="top", ha="left")

    scat(fig.add_subplot(gs[0, 0]), d["struct"], d["pooled"],
         r"$\Delta$ cold-drug", r"$\Delta$ temporal",
         "(a) across axes", r"$\rho$ = %.2f" % c["rho_struct_pooled"], False)
    scat(fig.add_subplot(gs[0, 1]), d["pooled"], d["seen"],
         r"$\Delta$ temporal", r"$\Delta$ seen",
         "(b) pooled vs seen", "$r$ = %.3f" % c["r_pooled_seen"], True)
    scat(fig.add_subplot(gs[0, 2]), d["pooled"], d["unseen"],
         r"$\Delta$ temporal", r"$\Delta$ unseen",
         "(c) pooled vs unseen", "$r$ = %+.2f" % c["r_pooled_unseen"], True)

    # (d) does each quantity reproduce when the same grid is split in half?
    axD = fig.add_subplot(gs[0, 3])
    framed(axD)
    panel(axD, "(d) split-half agreement")
    axD.title.set_fontsize(7.0)
    keys = ["pooled", "seen", "unseen"]
    xs = np.arange(len(keys))
    w = 0.36
    for k, (name, col) in enumerate([("cutoff", C["blue"]), ("source", C["orange"])]):
        axD.bar(xs + (k - 0.5) * w, [c["split_half"][name][f] for f in keys],
                w * 0.9, color=col, label="by " + name, zorder=3)
    axD.axhline(0, lw=0.6, color=BASE, zorder=4)
    axD.set_ylim(0, 1.0)
    axD.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axD.set_xticks(xs)
    axD.set_xticklabels(keys, fontsize=6.0)
    axD.set_ylabel("Pearson $r$ between halves", labelpad=2, fontsize=6.2)
    axD.tick_params(labelsize=5.6)
    axD.legend(loc="upper right", ncol=1, fontsize=5.8, frameon=False,
               handlelength=1.0, handletextpad=0.4, borderaxespad=0.2)

    save(fig, "figS_composition")


# =====================================================================
# Shared: the temporal encoder x objective grids and the ERM levels
# =====================================================================
def _temporal_grids():
    """Pooled and unseen-subgroup grids, ERM levels, and the column order.

    Each grid entry is a paired contrast against the *same encoder*'s ERM over
    the 15 source x cutoff cells with genotype on. The unseen subgroup is
    returned under both novelty keys.
    """
    from collections import defaultdict
    tg = P.OUT["temporal_delta_grid"]

    sub = P.GA[(P.GA.split == "temporal") & P.GA.genome
               & P.GA.source.isin(P.GENE_SRC) & P.GA.loss.isin(P.BENCH)]
    cells = defaultdict(dict)
    for _, r in sub.iterrows():
        cells[(r.model, r.source, r.cutoff)][r.loss] = r
    acc = {k: defaultdict(list) for k in ("drug", "scaffold")}
    for d in cells.values():
        if "erm" not in d:
            continue
        e = d["erm"]
        for l in P.ROBUST:
            if l not in d:
                continue
            for k in acc:
                col = f"{k}_unseen_auroc"
                acc[k][(d[l].model, l)].append(d[l][col] - e[col])
    uns = {k: {m: {l: float(np.mean(a[(m, l)])) for l in P.ROBUST if a[(m, l)]}
               for m in MODELS} for k, a in acc.items()}

    order = sorted(P.ROBUST,
                   key=lambda l: -np.nanmean([tg[m].get(l, np.nan) for m in MODELS]))

    t = P.GA[(P.GA.loss == "erm") & (P.GA.split == "temporal") & P.GA.genome
             & P.GA.source.isin(P.GENE_SRC)]
    lev = t.groupby("model").agg(pooled=("auroc", "mean"),
                                 seen=("drug_seen_auroc", "mean"),
                                 unseen=("drug_unseen_auroc", "mean"))
    return tg, uns, lev, order


# =====================================================================
# Appendix figure : the pooled grid, and the unseen subgroup under the
# scaffold key -- the two counterparts of Fig. 2e, which is the drug key
# =====================================================================
def figure_temporal_grid_supp() -> None:
    tg, uns, _, order = _temporal_grids()

    fig = plt.figure(figsize=(TEXTWIDTH, 2.30))
    gs = fig.add_gridspec(1, 2, wspace=0.22, left=0.070, right=0.945,
                          bottom=0.255, top=0.870)
    panels = [(tg, "(a) pooled temporal test"),
              (uns["scaffold"], "(b) unseen subgroup, scaffold key")]
    axes = []
    for i, (src, tag) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        axes.append(ax)
        M = np.array([[src[m].get(l, np.nan) for l in order] for m in MODELS])
        im = heatmap(ax, M, [ENC_LABEL[m] for m in MODELS],
                     [NICE_LOSS[l] for l in order], 0.045, tag, fontsize=5.0,
                     cmap=DIVERGE.reversed())
        ax.set_xticklabels([NICE_LOSS[l] for l in order], rotation=38,
                           ha="right", rotation_mode="anchor", fontsize=5.6)
        ax.tick_params(axis="y", labelsize=5.4)
        ax.title.set_fontsize(7.2)

    cb = fig.colorbar(im, ax=axes, fraction=0.014, pad=0.012, aspect=18)
    cb.set_ticks([-0.04, -0.02, 0, 0.02, 0.04])
    cb.set_ticklabels(["−4", "−2", "0", "+2", "+4"])
    cb.ax.tick_params(labelsize=6.0, length=0, pad=1.6)
    cb.set_label(r"$\Delta$AUROC ($\times100$)", fontsize=6.2, labelpad=3)
    cb.outline.set_visible(False)
    save(fig, "figS_temporal_pooled")


# =====================================================================
# Figure 2 : temporal novelty decomposition
# =====================================================================
def figure_temporal() -> None:
    drug = P.OUT["novelty"]["drug"]
    full, matched = drug["full_grid"], drug["matched"]
    x = np.arange(len(CUTOFFS))
    seen = np.array([full["seen_by_cutoff"][c] for c in CUTOFFS])
    unseen = np.array([full["unseen_by_cutoff"][c] for c in CUTOFFS])
    c_seen = np.array([matched["C_seen_by_cutoff"][c] for c in CUTOFFS])
    c_unseen = np.array([matched["C_unseen_by_cutoff"][c] for c in CUTOFFS])
    pooled = np.array([matched["pooled_by_cutoff"][c] for c in CUTOFFS])
    rand = matched["random_auroc"]
    rand_by_cut = np.array([matched["random_by_cutoff"][c] for c in CUTOFFS])
    train_by_cut = np.array([matched["train_by_cutoff"][c] for c in CUTOFFS])

    tg, uns, lev, order = _temporal_grids()
    unseen_grid = uns["drug"]          # the main text reads the drug key

    # Drawn at the width it is placed at (full \textwidth of the figure* block),
    # so nothing is rescaled. Top row is the decomposition, bottom row is the
    # encoder view: ERM levels beside the tail grid they are the baseline for.
    # Two independent row grids so the grid panel in the bottom row keeps a
    # near-square cell instead of being stretched to whatever is left over.
    fig = plt.figure(figsize=(TEXTWIDTH, 3.46))
    gsT = fig.add_gridspec(1, 3, wspace=0.40, left=0.055, right=0.988,
                           bottom=0.625, top=0.960)
    gsB = fig.add_gridspec(1, 16, wspace=0.0, left=0.055, right=0.955,
                           bottom=0.150, top=0.455)
    axA, axB, axC = (fig.add_subplot(gsT[0, i]) for i in range(3))

    # ---- (a) severity
    clean(axA)
    panel(axA, "(a) severity")
    # The reference is re-fit at every cutoff, so it rises with that cutoff's
    # training volume (panel b); the flat new-drug curve is the point.
    axA.plot(x, rand_by_cut, "-", lw=0.9, color=INK2, alpha=0.55, zorder=2,
             label="random\nreference")
    axA.plot([-0.4, 4.4], [0.5] * 2, lw=0.8, color=MUTED, alpha=0.7, zorder=2)
    axA.plot(x, seen, "-o", color=C["blue"], mec=SURFACE, mew=0.9, zorder=4,
             label="seen")
    # the pooled score, so its shortfall against the reference reads off the same
    # axis; it runs within 0.007 of seen because seen is 98% of the test, which
    # is why it is a dashed overlay and carried in the legend rather than labelled
    # on the curve
    axA.plot(x, rand_by_cut - pooled, "--", lw=0.9, color=INK, dashes=(2.6, 1.6),
             zorder=5, label="pooled")
    axA.plot(x, unseen, "-o", color=C["red"], mec=SURFACE, mew=0.9, zorder=4,
             label="unseen")
    axA.annotate("", xy=(2, seen[2] - 0.012), xytext=(2, unseen[2] + 0.012),
                 arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.8,
                                 shrinkA=0, shrinkB=0), zorder=5)
    axA.text(2.13, (seen[2] + unseen[2]) / 2, f"$G$ = {full['gap_auroc']:.3f}",
             fontsize=6.4, color=INK, va="center", ha="left")
    axA.text(-0.34, 0.492, "chance", color=MUTED, fontsize=6.0, va="top", ha="left")
    axA.set_ylim(0.44, 0.99)
    axA.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    # the right of the axis is reserved for the legend, which is anchored inside
    # it so no label can reach into panel (b)
    axA.set_xlim(-0.40, 6.05)
    axA.set_xticks(x)
    axA.set_xticklabels(CUTOFFS, fontsize=5.9)
    axA.legend(loc="center right", bbox_to_anchor=(1.0, 0.46), ncol=1,
               fontsize=6.0, frameon=False, handlelength=1.3,
               handletextpad=0.42, labelspacing=0.5, borderaxespad=0.15)
    axA.set_ylabel("temporal test AUROC", labelpad=2)

    # ---- (b) prevalence, both novelty keys
    clean(axB)
    panel(axB, "(b) prevalence")
    keys = [("drug", "drug identity", C["blue"]), ("scaffold", "scaffold", C["aqua"])]
    w = 0.25
    off = w + 0.012
    for k, (name, label, col) in enumerate(keys):
        share = np.array([100 * P.OUT["novelty"][name]["full_grid"]["pi_by_cutoff"][c]
                          for c in CUTOFFS])
        axB.bar(x + (k - 0.5) * off, share, w, color=col, label=label, zorder=3)
        if name == "drug":
            for xi, v in zip(x, share):
                axB.text(xi - 0.5 * off, v + 0.07, f"{v:.1f}", ha="center",
                         va="bottom", fontsize=6.0, color=INK)
    axB.set_ylim(0, 3.35)
    axB.set_yticks([0, 1, 2, 3])
    axB.set_xticks(x)
    # Second tick line: how much training data each cutoff actually buys. The
    # reference in (a) rises with exactly this quantity.
    _k = lambda v: (f"{v/1000:.1f}k" if v < 10000 else f"{v/1000:.0f}k")
    axB.set_xticklabels([f"{c}\n{_k(t)}" for c, t in zip(CUTOFFS, train_by_cut)],
                        fontsize=6.4, linespacing=1.25)
    axB.set_ylabel("unseen pairs (% of test)", labelpad=2)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.245), ncol=2,
               fontsize=6.2, frameon=False, handlelength=1.1,
               handletextpad=0.45, columnspacing=1.3, borderaxespad=0.0)

    # ---- (c) weighted diagnostic
    clean(axC)
    panel(axC, "(c) weighted diagnostic")
    axC.bar(x, c_seen, width=0.55, color=C["blue"], label="seen", zorder=3)
    axC.bar(x, c_unseen, width=0.55, bottom=c_seen + 0.0018, color=C["red"],
            label="unseen", zorder=3)
    for xi, (cs, cu) in enumerate(zip(c_seen, c_unseen)):
        axC.text(xi, cs + cu + 0.005, f"{100 * cu / (cs + cu):.0f}%", ha="center",
                 va="bottom", fontsize=6.0, color=INK)
    axC.set_ylim(0, 0.205)
    axC.set_yticks([0, 0.05, 0.10, 0.15, 0.20])
    axC.set_xticks(x)
    axC.set_xticklabels(CUTOFFS, fontsize=6.4)
    axC.set_ylabel(r"$C_{\rm seen}+C_{\rm unseen}$", labelpad=2)
    axC.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2,
               fontsize=6.2, frameon=False, handlelength=1.1,
               handletextpad=0.45, columnspacing=1.4, borderaxespad=0.0)

    # ---- (d) ERM levels per encoder, the baseline (e) is read against
    axD = fig.add_subplot(gsB[0, 0:7])
    framed(axD)
    panel(axD, "(d) ERM by encoder")
    morder = list(lev.sort_values("pooled", ascending=False).index)
    xs = np.arange(len(morder))
    w = 0.26
    for k, (col, lab, c) in enumerate([("pooled", "pooled", C["blue"]),
                                       ("seen", "seen", C["aqua"]),
                                       ("unseen", "unseen", C["orange"])]):
        axD.bar(xs + (k - 1) * w, [lev.loc[m, col] for m in morder], w * 0.92,
                color=c, label=lab, zorder=3)
    axD.set_ylim(0.0, 0.92)
    axD.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axD.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"], fontsize=5.8)
    axD.set_xlim(-0.58, len(morder) - 0.42)
    axD.set_xticks(xs)
    axD.set_xticklabels([ENC_LABEL[m] for m in morder], fontsize=4.9)
    axD.set_ylabel("test AUROC", labelpad=2)
    axD.legend(loc="upper center", bbox_to_anchor=(0.5, -0.185), ncol=3,
               fontsize=6.2, frameon=False, handlelength=1.1,
               handletextpad=0.45, columnspacing=1.5, borderaxespad=0.0)

    # ---- (e) objective vs same-encoder ERM, on the unseen subgroup
    # columns 7-8 are left empty: the gutter that (e)'s row labels sit in
    axE = fig.add_subplot(gsB[0, 9:16])
    M = np.array([[unseen_grid[m].get(l, np.nan) for l in order] for m in MODELS])
    im = heatmap(axE, M, [ENC_LABEL[m] for m in MODELS],
                 [NICE_LOSS[l] for l in order], 0.045, "(e) unseen subgroup",
                 fontsize=4.6, cmap=DIVERGE.reversed())
    axE.set_xticklabels([NICE_LOSS[l] for l in order], rotation=38, ha="right",
                        rotation_mode="anchor", fontsize=5.2)
    axE.tick_params(axis="y", labelsize=5.2)
    cb = fig.colorbar(im, ax=axE, fraction=0.017, pad=0.012, aspect=13)
    cb.set_ticks([-0.04, -0.02, 0, 0.02, 0.04])
    cb.set_ticklabels(["−4", "−2", "0", "+2", "+4"])
    cb.ax.tick_params(labelsize=6.0, length=0, pad=1.6)
    cb.set_label(r"$\Delta$AUROC ($\times100$)", fontsize=6.2, labelpad=3)
    cb.outline.set_visible(False)

    save(fig, "fig_temporal_decomp")
    print(f"  G={full['gap_auroc']:.3f} share={matched['seen_share']:.1f}% "
          f"pi={100 * full['pi_unseen']:.2f}%")


# =====================================================================
# Figure 3 : the tail trade-off (single column)
# =====================================================================
def figure_tail() -> None:
    tail = P.OUT["tail_recovery"]
    xs = np.array([100 * tail[l]["d_seen"] for l in P.ROBUST])
    ys = np.array([100 * tail[l]["d_unseen"] for l in P.ROBUST])

    fig, ax = plt.subplots(figsize=(COLWIDTH, 2.06))
    clean(ax, axis=None)
    ax.axhline(0, lw=0.7, color=BASE, zorder=1)
    ax.axvline(0, lw=0.7, color=BASE, zorder=1)
    ax.fill_between([-7.4, 0], 0, 2.6, color=C["red"], alpha=0.06, zorder=0, lw=0)
    ax.text(-7.15, 2.44, "recovers the unseen tail,\nat a cost to seen drugs",
            fontsize=6.2, color=INK2, va="top", ha="left", linespacing=1.2)
    grey = [i for i, l in enumerate(P.ROBUST) if l not in ("group_dro", "vrex")]
    ax.scatter(xs[grey], ys[grey], s=17, color=BASE, zorder=3, lw=0)
    for l, col, off in [("group_dro", C["red"], (7, 0)), ("vrex", C["blue"], (7, 5))]:
        i = P.ROBUST.index(l)
        ax.scatter(xs[i], ys[i], s=34, color=col, zorder=5, edgecolor=SURFACE, lw=0.9)
        ax.annotate("group DRO" if l == "group_dro" else "V-REx", (xs[i], ys[i]),
                    xytext=off, textcoords="offset points", fontsize=6.6,
                    color=INK, fontweight="bold", va="center")
    ax.scatter([0], [0], s=26, marker="D", color=INK, zorder=6, edgecolor=SURFACE,
               lw=0.9)
    ax.annotate("ERM", (0, 0), xytext=(8, -4), textcoords="offset points",
                fontsize=6.6, color=INK, fontweight="bold", va="center")
    i = P.ROBUST.index("edit_effect")
    ax.annotate("edit-effect", (xs[i], ys[i]), xytext=(0, -9),
                textcoords="offset points", fontsize=6.2, color=INK2, ha="center")
    ax.annotate("the other 10 objectives:\nno tail gain", (-0.55, -0.30),
                xytext=(-4.25, -0.95), textcoords="data", fontsize=6.2, color=INK2,
                ha="center", va="center", linespacing=1.2,
                arrowprops=dict(arrowstyle="-", color=BASE, lw=0.7, shrinkA=6,
                                shrinkB=9))
    ax.set_xlim(-7.4, 2.2)
    ax.set_ylim(-2.0, 2.6)
    ax.set_xlabel(r"$\Delta$AUROC, seen drugs ($\times100$)", labelpad=1.5)
    ax.set_ylabel(r"$\Delta$AUROC, unseen drugs ($\times100$)", labelpad=2)

    save(fig, "fig_tail")
    for l in ("group_dro", "vrex"):
        t = tail[l]
        print(f"  {l}: recurring {t['d_seen']:+.4f} new {t['d_unseen']:+.4f} "
              f"({t['positive']}/{t['n']})")


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    figure_structural()
    figure_temporal_grid_supp()
    figure_composition_supp()
    figure_temporal()
    figure_tail()
