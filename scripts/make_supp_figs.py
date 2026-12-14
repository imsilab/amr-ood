r"""Supplementary figures for the AMR-OOD paper, from the canonical numbers.

Reads ``scripts/paper_numbers.py`` so supplement figures, supplement tables, and
the main text all quote the same values.

Outputs (to the paper tree's figures/ when present, else <root>/figures/;
set AMROOD_FIGDIR to choose):
  figS1_temporal_synergy.png   -- encoder x objective temporal delta vs ERM
  figS2_distance.png           -- AUROC by Tanimoto distance to the training set
  figS3_temporal_grid.png      -- temporal penalty by source x cutoff and encoder
  figS4_genotype_gain.png      -- AMR-gene contribution per encoder and regime

Usage:  python scripts/make_supp_figs.py
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _figstyle import (  # noqa: E402
    plt, C, INK, INK2, MUTED, BASE, SURFACE, DIVERGE, SEQ, clean, panel,
)
import paper_numbers as P  # noqa: E402
from make_clean_figs import NICE_LOSS  # noqa: E402

# Write into the paper source tree when one is present, otherwise into
# <root>/figures. AMROOD_FIGDIR overrides both.
def _figdir():
    override = os.environ.get("AMROOD_FIGDIR")
    if override:
        return override
    paper = sorted(glob.glob(os.path.join(P.ROOT, "amr_ood", "star_*", "figures")))
    return paper[0] if paper else os.path.join(P.ROOT, "figures")


FIGDIR = _figdir()
MODELS = ["gcn", "gin", "mpnn", "gat", "attentivefp", "gatedgcn", "mlp"]
REGIME_LABEL = {"cold_drug": "cold-drug", "scaffold_cold": "cold-scaffold",
                "local_edit_cold": "local-edit"}


def fig_temporal_synergy() -> None:
    grid = P.OUT["temporal_delta_grid"]
    losses = sorted(P.ROBUST,
                    key=lambda l: -np.nanmean([grid[m].get(l, np.nan) for m in MODELS]))
    M = np.array([[grid[m].get(l, np.nan) for l in losses] for m in MODELS])
    vmax = 0.045
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    im = ax.imshow(M, cmap=DIVERGE, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(losses)))
    ax.set_xticklabels([NICE_LOSS[l] for l in losses], fontsize=7.3)
    ax.set_yticks(range(len(MODELS)))
    ax.set_yticklabels([m.upper() for m in MODELS], fontsize=8.5)
    for i in range(len(MODELS)):
        for j in range(len(losses)):
            v = M[i, j]
            if np.isnan(v):
                continue
            tc = "#ffffff" if abs(v) > vmax * 0.6 else INK
            ax.text(j, i, f"{v * 100:+.1f}", ha="center", va="center",
                    fontsize=6.6, color=tc)
    ax.set_xticks(np.arange(-.5, len(losses), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(MODELS), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.3)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="major", visible=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015)
    cb.set_label(r"$\Delta$AUROC vs same-encoder ERM ($\times100$)", fontsize=8.5)
    cb.outline.set_visible(False)
    out = os.path.join(FIGDIR, "figS1_temporal_synergy.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig_distance() -> None:
    on, off = P.OUT["distance_gene_on"], P.OUT["distance_gene_off"]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    clean(ax)
    x = np.arange(3)
    keys = ["near", "mid", "far"]
    ax.plot(x, [on[k] for k in keys], "-o", color=C["blue"], lw=2, ms=7,
            label="+ genotype")
    ax.plot(x, [off[k] for k in keys], "-o", color=C["orange"], lw=2, ms=7,
            label="species only")
    for k, key in enumerate(keys):
        ax.text(k, on[key] + 0.014, f"{on[key]:.3f}", ha="center", fontsize=8.5,
                color=C["blue"])
        ax.text(k, off[key] + 0.014, f"{off[key]:.3f}", ha="center", fontsize=8.5,
                color=C["orange"])
    ax.axhline(0.5, ls=":", lw=1.0, color=MUTED)
    ax.text(-0.12, 0.506, "chance", color=MUTED, fontsize=8, ha="left", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels([r"near ($>0.7$)", "mid (0.4–0.7)", r"far ($\leq0.4$)"],
                       fontsize=9)
    ax.set_xlim(-0.2, 2.25)
    ax.set_xlabel("max Tanimoto similarity to a training drug")
    ax.set_ylabel("cold-drug test AUROC")
    ax.set_ylim(0.46, 0.95)
    # One row above the axes: the lower-left corner is occupied by the chance
    # line and the species-only series, so an in-axes legend collides with both.
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2,
              fontsize=9, frameon=False, handlelength=1.4,
              handletextpad=0.5, columnspacing=2.2, borderaxespad=0.0)
    out = os.path.join(FIGDIR, "figS2_distance.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig_temporal_grid() -> None:
    sc = P.OUT["temporal_source_cutoff"]
    sources = ["BV-BRC", "EBI", "NCBI"]
    M = np.array([[sc[s][c] for c in P.CUTOFFS] for s in sources])
    enc = P.OUT["temporal_gene_on"]["by_encoder"]
    order = sorted(enc, key=lambda m: enc[m])

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(10.6, 3.3),
                                   gridspec_kw={"width_ratios": [1.15, 1.0]})
    im = axA.imshow(M, cmap=SEQ, vmin=0, vmax=0.45, aspect="auto")
    axA.set_xticks(range(len(P.CUTOFFS)))
    axA.set_xticklabels(P.CUTOFFS)
    axA.set_yticks(range(len(sources)))
    axA.set_yticklabels(sources)
    for i in range(len(sources)):
        for j in range(len(P.CUTOFFS)):
            v = M[i, j]
            axA.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8,
                     color="#ffffff" if v > 0.26 else INK)
    axA.set_xticks(np.arange(-.5, len(P.CUTOFFS), 1), minor=True)
    axA.set_yticks(np.arange(-.5, len(sources), 1), minor=True)
    axA.grid(which="minor", color=SURFACE, linewidth=1.3)
    axA.tick_params(which="minor", length=0)
    axA.grid(which="major", visible=False)
    axA.set_xlabel("training cutoff year")
    panel(axA, "(a) temporal penalty by source and cutoff")
    cb = fig.colorbar(im, ax=axA, fraction=0.045, pad=0.02)
    cb.set_label(r"$\Delta$AUROC", fontsize=8.5)
    cb.outline.set_visible(False)

    clean(axB)
    y = np.arange(len(order))
    axB.barh(y, [enc[m] for m in order], color=C["blue"], height=0.62, zorder=3)
    for yi, m in zip(y, order):
        axB.text(enc[m] + 0.002, yi, f"{enc[m]:.3f}", va="center", fontsize=8.5,
                 color=INK2)
    axB.set_yticks(y)
    axB.set_yticklabels([m.upper() for m in order], fontsize=8.5)
    axB.set_xlim(0, 0.175)
    axB.set_xlabel(r"temporal penalty $\Delta$AUROC")
    panel(axB, "(b) by drug encoder")

    fig.tight_layout(w_pad=1.6)
    out = os.path.join(FIGDIR, "figS3_temporal_grid.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def fig_genotype_gain() -> None:
    gg = P.OUT["genotype_gain_by_encoder"]
    regimes = ["random", "cold_drug", "scaffold_cold", "local_edit_cold", "temporal"]
    labels = {"random": "random", "cold_drug": "cold-drug",
              "scaffold_cold": "cold-scaffold", "local_edit_cold": "local-edit",
              "temporal": "temporal"}
    order = sorted(MODELS, key=lambda m: -np.mean([gg[r][m] for r in regimes]))
    M = np.array([[gg[r][m] for r in regimes] for m in order])
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    im = ax.imshow(M, cmap=SEQ, vmin=0.05, vmax=0.25, aspect="auto")
    ax.set_xticks(range(len(regimes)))
    ax.set_xticklabels([labels[r] for r in regimes], fontsize=8.5, rotation=20,
                       ha="right")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([m.upper() for m in order], fontsize=8.5)
    for i in range(len(order)):
        for j in range(len(regimes)):
            v = M[i, j]
            ax.text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7.6,
                    color="#ffffff" if v > 0.175 else INK)
    ax.set_xticks(np.arange(-.5, len(regimes), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(order), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.3)
    ax.tick_params(which="minor", length=0)
    ax.grid(which="major", visible=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label(r"AUROC(+genes) $-$ AUROC($-$genes)", fontsize=8.5)
    cb.outline.set_visible(False)
    out = os.path.join(FIGDIR, "figS4_genotype_gain.png")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    fig_temporal_synergy()
    fig_distance()
    fig_temporal_grid()
    fig_genotype_gain()
