#!/usr/bin/env python3
"""
Recreates the figure "Performance of similarity search / classifier head in
ICD-10 coding" (embedding_only) - now with 95% confidence intervals
(error bars) and the value printed above each CI.

Usage:
    Set ICD10_CSV / ICDO_CSV below and run the script (no arguments).

Output (PNG + SVG) goes to /home/alic/LLIT-RAG/Figure_revision
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
OUT_DIR = Path("/home/alic/LLIT-RAG/Figure_revision")

# Input files (set to None to skip)
ICD10_CSV = Path("/home/alic/LLIT-RAG/glmm/glmm_embedding_summary_ICD10.csv")
ICDO_CSV = Path("/home/alic/LLIT-RAG/glmm/glmm_embedding_summary_ICDO.csv")

# Colours as in the original figure
GREEN = "#4CC477"
BLUE = "#5471A8"
BAND_COLOR = "#DAF1E3"        # light green background band
BAND_HATCH_COLOR = "#A9C9B5"  # hatch lines in the upper band

# Background bands (in %), identical to the original figure.
# Adjust per task if the reference ranges differ for ICD-O.
BANDS = {
    "ICD-10": {"solid": (60, 79), "hatched": (81, 94)},
    "ICD-O": {"solid": (60, 79), "hatched": (81, 94)},
}

# Metrics: (label, value column, ci low, ci high, colour, hatched?)
METRICS = [
    ("Accuracy (exact match)", "accuracy", "accuracy_ci_low", "accuracy_ci_high", GREEN, False),
    ("Accuracy (partial match)", "partial_accuracy", "partial_accuracy_ci_low", "partial_accuracy_ci_high", GREEN, True),
    ("Weighted F1 (exact match)", "f1_exact_weighted", "f1_exact_weighted_ci_low", "f1_exact_weighted_ci_high", BLUE, False),
    ("Weighted F1 (partial match)", "f1_partial_weighted", "f1_partial_weighted_ci_low", "f1_partial_weighted_ci_high", BLUE, True),
]

# Panels: (method value in CSV, title template)
PANELS = [
    ("semantic_search", "Performance of similarity search in {task} coding"),
    ("classification", "Performance of classifier head in {task} coding"),
]

# Display names: regex (case-insensitive, matched against the "embedding"
# column) -> name in the figure. Order matters (first match wins).
DISPLAY_NAMES = [
    (r"qwen3-embedding-8b", "Qwen3-Embedding-8B"),
    (r"mxbai", "deepset-mxbai-embed"),
    (r"nomic", "Nomic Embed v2"),
    (r"sapbert", "SapBERT"),
    (r"jina-embeddings-v3", "jina-embeddings-v3"),
    (r"jina-embeddings-v2", "jina-embeddings-v2"),
    (r"e5", "mE5"),
    (r"medbert", "medBERT.de"),
    (r"modernbert", "ModernBERT"),
    (r"word2vec|w2v", "Word2Vec"),
]

# --------------------------------------------------------------------------
# Style (uniform, as in the prompt-ablation figure)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 12,
    "legend.fontsize": 13,
    "legend.title_fontsize": 12,
    "hatch.linewidth": 1.0,
    "svg.fonttype": "none",  # keep text editable in the SVG
})

BAR_WIDTH = 0.21
VALUE_FONTSIZE = 8.5
ERR_KW = dict(ecolor="#222222", elinewidth=1.0, capsize=3, capthick=1.0)


def display_name(model_id: str) -> str:
    for pattern, name in DISPLAY_NAMES:
        if re.search(pattern, str(model_id), flags=re.IGNORECASE):
            return name
    return str(model_id).split("/")[-1]


def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = df.columns.str.strip()
    needed = {"embedding", "method", "llm"} | {c for m in METRICS for c in m[1:4]}
    missing = needed - set(df.columns)
    if missing:
        sys.exit(f"[{path}] fehlende Spalten: {sorted(missing)}")
    # Only the pure embedding results (no LLM re-ranking)
    df = df[df["llm"].astype(str).str.strip() == "embedding_only"].copy()
    df["name"] = df["embedding"].map(display_name)
    return df


def draw_bands(ax, bands):
    lo, hi = bands["solid"]
    ax.axhspan(lo, hi, facecolor=BAND_COLOR, edgecolor="none", zorder=0)
    lo, hi = bands["hatched"]
    ax.add_patch(Rectangle(
        (0, lo), 1, hi - lo, transform=ax.get_yaxis_transform(),
        facecolor=BAND_COLOR, edgecolor=BAND_HATCH_COLOR, hatch="//",
        linewidth=0, zorder=0,
    ))


def draw_panel(ax, df_panel: pd.DataFrame, title: str, bands):
    # Sort by exact-match accuracy (descending); ties -> partial-match accuracy.
    # Sorting uses the values as displayed (in %, 1 decimal), so models that
    # show the same exact accuracy (e.g. 35.8 vs 35.8) are ranked by partial.
    df_panel = df_panel.assign(
        _exact=(df_panel["accuracy"] * 100).round(1),
        _partial=(df_panel["partial_accuracy"] * 100).round(1),
    )
    df_panel = (df_panel
                .sort_values(["_exact", "_partial"], ascending=[False, False],
                             kind="mergesort")
                .reset_index(drop=True))
    x = np.arange(len(df_panel))
    offsets = (np.arange(len(METRICS)) - (len(METRICS) - 1) / 2) * BAR_WIDTH

    draw_bands(ax, bands)
    ax.yaxis.grid(True, linestyle="--", color="#DDDDDD", linewidth=1, zorder=0)
    ax.set_axisbelow(True)

    for off, (label, col, lo_col, hi_col, color, hatched) in zip(offsets, METRICS):
        val = df_panel[col].to_numpy(float) * 100
        lo = df_panel[lo_col].to_numpy(float) * 100
        hi = df_panel[hi_col].to_numpy(float) * 100
        yerr = np.vstack([np.clip(val - lo, 0, None), np.clip(hi - val, 0, None)])

        ax.bar(x + off, val, BAR_WIDTH, color=color, edgecolor="black",
               linewidth=0.7, hatch="//" if hatched else None, zorder=3,
               yerr=yerr, error_kw={**ERR_KW, "zorder": 4})

        for xi, v, h in zip(x + off, val, hi):
            if np.isnan(v):
                continue
            top = h if not np.isnan(h) else v
            ax.text(xi, top + 0.8, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=VALUE_FONTSIZE, zorder=5)

    ax.set_title(title, pad=10)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.set_xlim(-0.5 - 0.55, len(df_panel) - 0.5 + 0.05)
    ax.set_xticks(x)
    ax.set_xticklabels(df_panel["name"], rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    handles = [
        Patch(facecolor=m[4], edgecolor="black", hatch="//" if m[5] else None, label=m[0])
        for m in METRICS
    ]
    # order so that column 1 = green, column 2 = blue (as in the original)
    ax.legend(handles=handles, title="Metric", loc="upper right", ncol=2,
              frameon=True, edgecolor="black", fancybox=True, framealpha=1)


def make_figure(csv_path: Path, task: str, out_dir: Path = OUT_DIR):
    df = load_csv(csv_path)
    panels = [(m, t) for m, t in PANELS if (df["method"] == m).any()]
    if not panels:
        sys.exit(f"[{csv_path}] keine embedding_only-Zeilen gefunden.")

    fig, axes = plt.subplots(len(panels), 1, figsize=(16, 8.2 * len(panels)))
    axes = np.atleast_1d(axes)

    for ax, (method, title) in zip(axes, panels):
        sub = df[df["method"] == method]
        dup = sub["name"][sub["name"].duplicated()].unique()
        if len(dup):
            print(f"Warnung ({task}, {method}): mehrere Zeilen für {list(dup)} - nehme die erste.")
            sub = sub.drop_duplicates("name", keep="first")
        draw_panel(ax, sub, title.format(task=task), BANDS[task])

    fig.tight_layout(h_pad=3)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"embedding_performance_{task.replace('-', '').lower()}"
    for ext in ("png", "svg"):
        out = out_dir / f"{stem}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"gespeichert: {out}")
    plt.close(fig)


def main():
    if ICD10_CSV is None and ICDO_CSV is None:
        sys.exit("Bitte ICD10_CSV und/oder ICDO_CSV oben im Skript setzen.")
    if ICD10_CSV is not None:
        make_figure(ICD10_CSV, "ICD-10", OUT_DIR)
    if ICDO_CSV is not None:
        make_figure(ICDO_CSV, "ICD-O", OUT_DIR)


if __name__ == "__main__":
    main()