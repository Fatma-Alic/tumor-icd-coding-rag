#!/usr/bin/env python3
"""
Recreates the figure "Comparison of methods (similarity search, classifier,
zero-shot, three-shot, RAG) for ICD-10 / ICD-O coding" - with 95% confidence
intervals (error bars) and the value printed above each CI.

Data:
  - glmm_embedding_summary_<CODING>.csv  (Qwen rows: embedding_only + RAG)
  - glmm_baseline_summary_<CODING>.csv   (zero_shot, three_shot)

Just run the script; paths are set below.
"""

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
GLMM_DIR = Path("/home/alic/LLIT-RAG/glmm")
OUT_DIR = Path("/home/alic/LLIT-RAG/Figure_revision")

# Coding system -> (embedding summary, baseline summary, figure title, background bands)
TASKS = {
    "ICD-10": dict(
        embedding_csv=GLMM_DIR / "glmm_embedding_summary_ICD10.csv",
        baseline_csv=GLMM_DIR / "glmm_baseline_summary_ICD10.csv",
        title="Comparison of methods (similarity search, classifier, zero-shot, three-shot, RAG) for ICD-10 coding",
        bands={"solid": (60, 79), "hatched": (81, 94)},
    ),
    "ICD-O": dict(
        embedding_csv=GLMM_DIR / "glmm_embedding_summary_ICDO.csv",
        baseline_csv=GLMM_DIR / "glmm_baseline_summary_ICDO.csv",
        title="Comparison of methods (similarity search, classifier, zero-shot, three-shot, RAG) for ICD-O coding",
        bands={"solid": (55, 75), "hatched": (84, 96)},
    ),
}

# Which embedding model is shown (matched case-insensitively in the "embedding" column)
EMBEDDING = "Qwen3-Embedding-8B"

# Output file name (without extension); one figure with both panels
OUT_STEM = "method_comparison_qwen"

# Colours as in the original figure
GREY = "#7A7A7A"
MODELS = [  # (llm value in CSV, finetuned, legend label, colour)
    ("Llama-3.1-8B", 0, "Llama 3.1 8B (base)", "#0072B2"),
    ("Llama-3.1-8B", 1, "Llama 3.1 8B (PEFT)", "#56B4E9"),
    ("Llama-3.3-70B", 0, "Llama 3.3 70B (base)", "#D55E00"),
    ("Llama-3.3-70B", 1, "Llama 3.3 70B (PEFT)", "#E69F00"),
]
BAND_COLOR = "#E5F5EC"
BAND_HATCH_COLOR = "#A9C9B5"

# Metrics: (value column, ci low, ci high, hatched?)
METRICS = [
    ("accuracy", "accuracy_ci_low", "accuracy_ci_high", False),                        # exact match
    ("partial_accuracy", "partial_accuracy_ci_low", "partial_accuracy_ci_high", True),  # partial match
]

# Groups on the x axis: (label, source, method, llm filter)
#   source "embedding" + llm "embedding_only" -> grey bars (embedding model only)
#   otherwise one exact/partial pair per LLM in MODELS
GROUPS = [
    ("Similarity search", "embedding", "semantic_search", "embedding_only"),
    ("Classifier head", "embedding", "classification", "embedding_only"),
    ("Zero-shot w/o examples", "baseline", "zero_shot", "llm"),
    ("Three-shot", "baseline", "three_shot", "llm"),
    ("RAG (similarity search)", "embedding", "semantic_search", "llm"),
    ("RAG (classifier head)", "embedding", "classification", "llm"),
]

# --------------------------------------------------------------------------
# Style (uniform with the other figures)
# --------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "xtick.labelsize": 13,
    "ytick.labelsize": 11,
    "legend.fontsize": 12,
    "hatch.linewidth": 1.0,
    "svg.fonttype": "none",  # keep text editable in the SVG
})

BAR_WIDTH = 0.8          # x units per bar
GROUP_GAP = 2.2          # gap between groups, in bar widths
GROUP_GAP_SMALL = 4.5    # gap after the two-bar (grey) groups, so the labels do not overlap
VALUE_FONTSIZE = 8
ERR_KW = dict(ecolor="#222222", elinewidth=0.9, capsize=2.5, capthick=0.9, zorder=4)


# --------------------------------------------------------------------------
def read_summary(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df["llm"] = df["llm"].astype(str).str.strip()
    df["finetuned"] = pd.to_numeric(df["finetuned"], errors="coerce")
    return df


def pick(df: pd.DataFrame, method: str, llm: str, finetuned=None) -> pd.Series:
    sel = (df["method"] == method) & (df["llm"] == llm)
    if finetuned is not None:
        sel &= df["finetuned"] == finetuned
    rows = df[sel]
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} Zeilen statt 1 für method={method}, llm={llm}, finetuned={finetuned}")
    return rows.iloc[0]


def draw_bands(ax, bands):
    lo, hi = bands["solid"]
    ax.axhspan(lo, hi, facecolor=BAND_COLOR, edgecolor="none", zorder=0)
    lo, hi = bands["hatched"]
    ax.add_patch(Rectangle((0, lo), 1, hi - lo, transform=ax.get_yaxis_transform(),
                           facecolor=BAND_COLOR, edgecolor=BAND_HATCH_COLOR, hatch="//",
                           linewidth=0, zorder=0))


def bar_with_ci(ax, x, row, metric, color):
    col, lo_col, hi_col, hatched = metric
    v = float(row[col]) * 100
    lo = float(row[lo_col]) * 100
    hi = float(row[hi_col]) * 100
    ax.bar(x, v, BAR_WIDTH, color=color, edgecolor="black", linewidth=0.7,
           hatch="//" if hatched else None, zorder=3,
           yerr=[[max(v - lo, 0)], [max(hi - v, 0)]], error_kw=ERR_KW)
    ax.text(x, (hi if not np.isnan(hi) else v) + 1.0, f"{v:.1f}", ha="center", va="bottom",
            fontsize=VALUE_FONTSIZE, zorder=5)


def draw_panel(ax, task: str, cfg: dict):
    emb = read_summary(cfg["embedding_csv"])
    emb = emb[emb["embedding"].astype(str).str.contains(EMBEDDING, case=False, regex=False)]
    if emb.empty:
        raise ValueError(f"{cfg['embedding_csv']}: keine Zeilen für {EMBEDDING}")
    base = read_summary(cfg["baseline_csv"])
    sources = {"embedding": emb, "baseline": base}

    draw_bands(ax, cfg["bands"])
    ax.yaxis.grid(True, linestyle="--", color="#E3E3E3", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    cursor = 0.0
    centers, labels = [], []
    for label, source, method, llm in GROUPS:
        df = sources[source]
        start = cursor
        if llm == "embedding_only":
            row = pick(df, method, "embedding_only")
            for metric in METRICS:
                bar_with_ci(ax, cursor, row, metric, GREY)
                cursor += BAR_WIDTH
        else:
            for llm_name, ft, _, color in MODELS:
                row = pick(df, method, llm_name, ft)
                for metric in METRICS:
                    bar_with_ci(ax, cursor, row, metric, color)
                    cursor += BAR_WIDTH
        centers.append((start + cursor - BAR_WIDTH) / 2)
        labels.append(label)
        cursor += (GROUP_GAP_SMALL if llm == "embedding_only" else GROUP_GAP) * BAR_WIDTH

    ax.set_title(cfg["title"], pad=14)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 121, 20))
    ax.set_xlim(-2.0 * BAR_WIDTH, cursor - (GROUP_GAP - 0.6) * BAR_WIDTH)
    ax.set_xticks(centers)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="x", length=0, pad=6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # Legend: column 1 = Metric, column 2 = Model (bold column headers)
    blank = Patch(visible=False)
    handles = [blank,
               Patch(facecolor="white", edgecolor="black", label="Exact match"),
               Patch(facecolor="white", edgecolor="black", hatch="//", label="Partial match"),
               blank, blank,
               blank] + [Patch(facecolor=c, edgecolor="black") for *_, c in MODELS]
    texts = ["Metric", "Exact match", "Partial match", "", "",
             "Model"] + [m[2] for m in MODELS]
    leg = ax.legend(handles, texts, loc="upper right", ncol=2, frameon=True,
                    edgecolor="black", framealpha=1, fancybox=True,
                    handlelength=2.0, columnspacing=1.6)
    for t in leg.get_texts():
        if t.get_text() in ("Metric", "Model"):
            t.set_fontweight("bold")


def main():
    tasks = [(t, c) for t, c in TASKS.items()
             if c["embedding_csv"].is_file() and c["baseline_csv"].is_file()]
    for t, c in TASKS.items():
        if (t, c) not in tasks:
            print(f"übersprungen ({t}): Datei fehlt - {c['embedding_csv']} / {c['baseline_csv']}")
    if not tasks:
        raise SystemExit("Keine Eingabedateien gefunden.")

    fig, axes = plt.subplots(len(tasks), 1, figsize=(16, 6.8 * len(tasks)))
    axes = np.atleast_1d(axes)
    for ax, (task, cfg) in zip(axes, tasks):
        draw_panel(ax, task, cfg)

    fig.tight_layout(h_pad=3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        out = OUT_DIR / f"{OUT_STEM}.{ext}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"gespeichert: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()