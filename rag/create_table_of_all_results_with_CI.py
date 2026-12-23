"""GLMM-Auswertung fuer ICD10 und ICDO, inklusive Word2Vec-Sonderfall.
Konfiguration unten pruefen. Word2Vec wird nur als Semantic Search gewertet.
Pro Kodiersystem werden Data, Embedding-IDs und Summary separat geschrieben.
"""

import os

import re

import csv

import json

import math

import unicodedata

from collections import Counter, defaultdict

from typing import Dict, List, Optional, Tuple

import numpy as np

# =====================================================================

# EINSTELLUNGEN – relativ zum Ordner dieses Skripts

# =====================================================================

CODING = "ICD10"

ROOTS = {

    "semantic_search": "ICD10/ChromaDB/Tumordiagnose/Prompt_check",

    "classification":  "ICD10/Classifier/Tumordiagnose/Prompt_check",

}

# Was am Ende des Ordnernamens entfernt wird, um den Namen des Embedding-Modells zu erhalten

FOLDER_SUFFIX = {

    "semantic_search": rf"_{CODING}_shots_questions(?:_\d+)?",

    "classification":  rf"_classifier_predictions(?:_\d+)?_{CODING}_shots_questions(?:_\d+)?",

}

LLMS = ["Llama-3.1-8B", "Llama-3.3-70B"]

VARIANTS = {"LLM_base": 0, "LLM_peft": 1}        # Ordnername -> finetuned

SUBSET = "Filtered"

CASE_IDS_FILE = "/home/alic/LLIT-RAG/GLMM/glmm_prompt/case_ids_ICD10.csv"        # aus der Prompt-Tabelle

OUTPUT_DIR = "glmm"

EXPECTED_CASES = 2024

EXPECTED_EMBEDDINGS = 9

RESPONSE_FILENAME: Optional[str] = None          # None = genau eine responses_epoch_*.json je Ordner

WRITE_AUDIT = False                              # True: zusätzlich Quelle (Datei, Position) je Zeile

CSV_SEP = ";"

CI_LEVEL = 0.95                                  # Konfidenzniveau (Clopper-Pearson und Bootstrap)

F1_BOOTSTRAP = 5000                              # Bootstrap-Wiederholungen für die F1-KIs (0 = keine F1-KIs)

BOOTSTRAP_SEED = 42                              # fester Seed -> F1-KIs bei jedem Lauf identisch

EMBEDDING_ONLY = "embedding_only"                # llm-Wert der Zeilen "nur Embedding-Modell"

# Separate Konfiguration; ICDO-Pfade und Fallzahl ggf. anpassen.
CONFIG = {
    "ICD10": dict(
        folder="/home/alic/LLIT-RAG/ICD10",
        subfolder="Tumordiagnose/Prompt_check", tag="ICD10", cases=2024,
        case_ids="/home/alic/LLIT-RAG/GLMM/glmm_prompt/case_ids_ICD10.csv",
        word2vec="/home/alic/LLIT-RAG/ICD10/Word2Vec_output/Tumordiagnose",
        # Baselines ohne Embedding: method -> (Wurzelordner, Anfang des Ergebnisordners in .../Filtered/)
        baselines={
            "zero_shot":  ("/home/alic/LLIT-RAG/ICD10/Zero-shot-prompting/Tumordiagnose/Prompt_check",
                           "Only_GTDS_ICD10"),
            "three_shot": ("/home/alic/LLIT-RAG/ICD10/Random/Tumordiagnose/Prompt_check",
                           "random3_from_catalog_ICD10"),
        },
    ),
    "ICDO": dict(
        folder="/home/alic/LLIT-RAG/ICDO",
        subfolder="Label", tag="ICDO", cases=2024,
        case_ids="/home/alic/LLIT-RAG/GLMM/glmm_icdo/case_ids_ICDO.csv",
        word2vec="/home/alic/LLIT-RAG/ICDO/Word2Vec/Label",
        baselines={
            "zero_shot":  ("/home/alic/LLIT-RAG/ICDO/Zero-shot-prompting_ICDO/Label",
                           "Only_GTDS_ICDO"),
            "three_shot": ("/home/alic/LLIT-RAG/ICDO/Random/Label",
                           "random3_from_catalog_ICDO_shot_questions"),
        },
    ),
}
WORD2VEC_VARIANTS = ("LLM_base", "LLM_peft")
WORD2VEC_LLMS = LLMS


def configure(coding):
    global CODING, ROOTS, FOLDER_SUFFIX, CASE_IDS_FILE, EXPECTED_CASES
    CODING = coding
    cfg = CONFIG[coding]
    folder, tag = cfg["folder"], re.escape(cfg["tag"])
    subfolder = cfg["subfolder"]
    ROOTS = {"semantic_search": f"{folder}/ChromaDB/{subfolder}",
             "classification": f"{folder}/Classifier/{subfolder}"}
    FOLDER_SUFFIX = {
        "semantic_search": rf"_{tag}_shots_questions(?:_\d+)?",
        "classification": rf"_classifier(?:_icdo)?_predictions(?:_\d+)?_{tag}_shots_questions(?:_\d+)?",
    }
    CASE_IDS_FILE = cfg["case_ids"]
    EXPECTED_CASES = cfg["cases"]


HEADER = ["correct", "partial_correct", "embedding_id", "method", "llm", "finetuned", "case_id", "validity"]

F1_NAMES = ["f1_exact_macro", "f1_exact_weighted", "f1_partial_macro", "f1_partial_weighted"]

SUMMARY_HEADER = (["embedding_id", "embedding", "method", "llm", "finetuned", "n",

                   "correct", "accuracy", "accuracy_ci_low", "accuracy_ci_high",

                   "partial_correct", "partial_accuracy", "partial_accuracy_ci_low", "partial_accuracy_ci_high",

                   "invalid", "invalid_rate", "invalid_rate_ci_low", "invalid_rate_ci_high"]

                  + [c for k in F1_NAMES for c in (k, k + "_ci_low", k + "_ci_high")])

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

Cell = Tuple[str, str, str, int]   # (embedding_key, method, llm, finetuned)

def resolve(path: str) -> str:

    return path if os.path.isabs(path) else os.path.normpath(os.path.join(SCRIPT_DIR, path))

def nfc(s: str) -> str:

    return unicodedata.normalize("NFC", s)

# =====================================================================

# Bewertung (identisch zum Analyse-Skript / Paper)

# =====================================================================

ICD_CODE_PATTERN = re.compile(r"^[A-Z]\d{1,2}(?:\.\d{1,2})?$", re.IGNORECASE)
FIRST_CODE_IN_TEXT_PATTERN = re.compile(
    r"\b(?<![\w/])[A-Z](?![A-Z])\d{1,2}(?:\.\d{1,2})?(?!\.\d|\w|-|/)"
)

def is_code_valid(code: str) -> bool:

    return bool(code) and bool(ICD_CODE_PATTERN.match(code.strip()))

def norm_code(code: str) -> str:

    return code.strip().upper()

def get_base_code(code: str) -> str:

    return norm_code(code).split(".")[0]

def find_first_code(text: str) -> Optional[str]:

    if not text:

        return None

    m = FIRST_CODE_IN_TEXT_PATTERN.search(text)

    return m.group(0).upper() if m else None

def check_answer(true_answer: str, generated_answer: str) -> str:

    if not generated_answer or not generated_answer.strip():

        return "invalid answer"

    generated_answer = generated_answer.strip()

    if is_code_valid(true_answer):

        first_code = find_first_code(generated_answer)

        if not first_code or not is_code_valid(first_code):

            return "invalid answer"

        if norm_code(first_code) == norm_code(true_answer):

            return "exact match"

        if get_base_code(first_code) == get_base_code(true_answer):

            return "partial match code"

        return "false code"

    if true_answer in ["Ja", "Nein"]:

        m = re.search(r"\b(ja|nein)\b", generated_answer.lower())

        if not m:

            return "invalid answer"

        return "exact match" if m.group(0) == true_answer.lower() else "false bool"

    return "invalid answer"

# =====================================================================

# Clopper-Pearson (exaktes Binomial-Konfidenzintervall), wie im Analyse-Skript

# =====================================================================

def _binom_cdf(k: int, n: int, p: float) -> float:

    """P(X <= k) für X ~ Bin(n, p), numerisch stabil über Logarithmen."""

    if p <= 0.0:

        return 1.0

    if p >= 1.0:

        return 1.0 if k >= n else 0.0

    lp, lq = math.log(p), math.log1p(-p)

    lg = math.lgamma

    logs = [lg(n + 1) - lg(i + 1) - lg(n - i + 1) + i * lp + (n - i) * lq for i in range(k + 1)]

    m = max(logs)

    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))

def _bisect(f, lo: float = 0.0, hi: float = 1.0, it: int = 60) -> float:

    """Nullstelle einer in p monoton steigenden Funktion f auf [lo, hi]."""

    for _ in range(it):

        mid = (lo + hi) / 2

        if f(mid) < 0:

            lo = mid

        else:

            hi = mid

    return (lo + hi) / 2

from scipy.stats import binomtest


def clopper_pearson(k: int, n: int, conf: float = CI_LEVEL) -> Tuple[float, float]:
    if n <= 0 or not 0 <= k <= n or not 0 < conf < 1:
        raise ValueError("Ungueltige Parameter fuer Clopper-Pearson")
    ci = binomtest(k, n).proportion_ci(confidence_level=conf, method="exact")
    return round(float(ci.low), 4), round(float(ci.high), 4)


def clopper_pearson_bisect(k: int, n: int, conf: float = CI_LEVEL) -> Tuple[float, float]:

    """Gleiches Intervall ohne scipy (Bisektion); dient auch als unabhängige Kontrolle."""

    if n <= 0:

        return 0.0, 0.0

    a = 1.0 - conf

    # untere Grenze: P(X >= k | p) = a/2 ; obere Grenze: P(X <= k | p) = a/2

    lo = 0.0 if k == 0 else _bisect(lambda p: (1.0 - _binom_cdf(k - 1, n, p)) - a / 2)

    hi = 1.0 if k == n else _bisect(lambda p: a / 2 - _binom_cdf(k, n, p))

    return round(lo, 4), round(hi, 4)

def scores(true_answer: str, generated_answer: str) -> Tuple[int, int]:

    cat = check_answer(str(true_answer).strip(), generated_answer or "")

    return int(cat == "exact match"), int(cat in ("exact match", "partial match code"))

def validity(true_answer: str, generated_answer: str) -> str:

    """'invalid' bei leerer Antwort / keiner gültigen Code-Angabe, sonst 'valid'."""

    cat = check_answer(str(true_answer).strip(), generated_answer or "")

    return "invalid" if cat == "invalid answer" else "valid"

# =====================================================================

# F1 – 1:1 aus dem Analyse-Skript (analyze_multiple_responses_with_F1_CI.py)

# =====================================================================

def compute_f1_per_class(

    items: List[Dict[str, Optional[str]]],

    mode: str = "exact"

) -> Tuple[Dict[str, Dict[str, float]], float, float]:

    """Unverändert aus dem Analyse-Skript: F1 je Klasse sowie Macro-/Weighted-F1 (exact/partial)."""

    assert mode in ("exact", "partial")

    gt_key = "gt_code" if mode == "exact" else "gt_base"

    pr_key = "pred_code" if mode == "exact" else "pred_base"

    # Nur Items verwenden, die einen gültigen GT-Code haben

    filtered = [it for it in items if it.get(gt_key)]

    if not filtered:

        return {}, 0.0, 0.0

    labels = sorted(set(it[gt_key] for it in filtered))

    per_class: Dict[str, Dict[str, float]] = {}

    # Support (Anzahl GT pro Klasse)

    support = defaultdict(int)

    for it in filtered:

        support[it[gt_key]] += 1

    # Zähle TP/FP/TN/FN pro Klasse

    for label in labels:

        tp = fp = tn = fn = 0

        for it in filtered:

            gt = it.get(gt_key)

            pr = it.get(pr_key)  # kann None sein (invalid/no prediction), zählt als FN für die GT-Klasse

            if gt == label and pr == label:

                tp += 1

            elif gt != label and pr == label:

                fp += 1

            elif gt == label and pr != label:

                # inkl. pr is None => FN

                fn += 1

            else:

                # gt != label und (pr != label oder None) => TN

                tn += 1

        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0

        recall    = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0

        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        per_class[label] = {

            "support": support[label],

            "precision": round(precision, 6),

            "recall": round(recall, 6),

            "f1": round(f1, 6),

            "tp": tp, "fp": fp, "tn": tn, "fn": fn

        }

    # Aggregation

    macro = sum(cls["f1"] for cls in per_class.values()) / len(per_class) if per_class else 0.0

    total_support = sum(support.values())

    weighted = sum(cls["f1"] * cls["support"] for cls in per_class.values()) / total_support if total_support > 0 else 0.0

    return per_class, round(macro, 6), round(weighted, 6)

def f1_items(pairs: List[Tuple[str, Optional[str]]]) -> List[Dict[str, Optional[str]]]:

    """icd_items wie in analyze_responses() des Analyse-Skripts: nur Einträge mit gültigem GT-Code,

    Vorhersage = erster gültiger Code in der Antwort (sonst None)."""

    icd_items = []

    for true_answer, generated_answer in pairs:

        if is_code_valid(true_answer):

            gt_code = norm_code(true_answer)

            gt_base = get_base_code(gt_code)

            pred_code = None

            first = find_first_code(generated_answer or "")

            if first and is_code_valid(first):

                pred_code = norm_code(first)

            pred_base = get_base_code(pred_code) if pred_code else None

            icd_items.append({

                "gt_code": gt_code,

                "gt_base": gt_base,

                "pred_code": pred_code,

                "pred_base": pred_base

            })

    return icd_items

def f1_point(items) -> Dict[str, float]:

    _, macro_e, weighted_e = compute_f1_per_class(items, mode="exact")

    _, macro_p, weighted_p = compute_f1_per_class(items, mode="partial")

    return {"f1_exact_macro": macro_e, "f1_exact_weighted": weighted_e,

            "f1_partial_macro": macro_p, "f1_partial_weighted": weighted_p}

_BOOT_IDX: Dict[int, np.ndarray] = {}

def boot_indices(n: int) -> np.ndarray:

    """Bootstrap-Stichproben (Fall-Indizes). Gleicher Seed -> alle Kombinationen mit denselben

    Stichproben (gepaart, da die Fälle überall nach case_id sortiert sind)."""

    if n not in _BOOT_IDX:

        _BOOT_IDX[n] = np.random.default_rng(BOOTSTRAP_SEED).integers(0, n, size=(F1_BOOTSTRAP, n))

    return _BOOT_IDX[n]

def f1_many(gt: List[str], pred: List[Optional[str]], idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    """Macro-/Weighted-F1 für viele Stichproben auf einmal (Zeilen von idx), gleiche Definition wie

    compute_f1_per_class: Klassen = GT-Codes der Stichprobe, Vorhersage None = falsch."""

    codes = {c: i for i, c in enumerate(sorted(set(gt) | {p for p in pred if p is not None}))}

    k = len(codes)

    g_all = np.array([codes[c] for c in gt], dtype=np.int64)

    p_all = np.array([codes[p] if p is not None else -1 for p in pred], dtype=np.int64)

    macros, weighteds = [], []

    for start in range(0, len(idx), 250):                  # in Blöcken, damit der Speicher klein bleibt

        rows = idx[start:start + 250]

        b = len(rows)

        g, p = g_all[rows], p_all[rows]

        off = (np.arange(b, dtype=np.int64) * k)[:, None]

        support = np.bincount((g + off).ravel(), minlength=b * k).reshape(b, k)

        tp = np.bincount((g + off)[p == g], minlength=b * k).reshape(b, k)

        predicted = np.bincount((p + off)[p >= 0], minlength=b * k).reshape(b, k)

        with np.errstate(divide="ignore", invalid="ignore"):

            precision = np.where(predicted > 0, tp / predicted, 0.0)       # tp + fp

            recall = np.where(support > 0, tp / support, 0.0)               # tp + fn

            f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)

        f1 = np.round(f1, 6)

        present = support > 0

        macros.append((f1 * present).sum(axis=1) / present.sum(axis=1))

        weighteds.append((f1 * support).sum(axis=1) / support.sum(axis=1))

    return np.concatenate(macros), np.concatenate(weighteds)

def f1_with_ci(items) -> Dict[str, Tuple[float, object, object]]:

    """{name: (F1, KI unten, KI oben)}; F1 exakt wie im Analyse-Skript, KI per Perzentil-Bootstrap."""

    point = f1_point(items)

    out = {k: (v, "NA", "NA") for k, v in point.items()}

    if not items or F1_BOOTSTRAP <= 0:

        return out

    a = 1.0 - CI_LEVEL

    idx = boot_indices(len(items))

    for mode in ("exact", "partial"):

        gk, pk = ("gt_code", "pred_code") if mode == "exact" else ("gt_base", "pred_base")

        gt, pred = [it[gk] for it in items], [it[pk] for it in items]

        # Selbstkontrolle: auf der Originalstichprobe muss dieselbe Zahl wie im Analyse-Skript herauskommen

        m0, w0 = f1_many(gt, pred, np.arange(len(items))[None, :])

        if abs(m0[0] - point[f"f1_{mode}_macro"]) > 2e-6 or abs(w0[0] - point[f"f1_{mode}_weighted"]) > 2e-6:

            raise RuntimeError(f"Bootstrap-F1 ({mode}) weicht von compute_f1_per_class ab")

        macro, weighted = f1_many(gt, pred, idx)

        for name, vals in (("macro", macro), ("weighted", weighted)):

            lo, hi = np.percentile(vals, [100 * a / 2, 100 * (1 - a / 2)])

            key = f"f1_{mode}_{name}"

            out[key] = (point[key], round(float(lo), 4), round(float(hi), 4))

    return out

def row_stats(pairs: List[Tuple[str, Optional[str]]]) -> dict:

    """Alle Kennzahlen einer Übersichtszeile. pairs = [(true_answer, Antwort)] nach case_id sortiert;

    Antwort = LLM-Antwort bzw. beim embedding_only das Top-1 (letztes Beispiel)."""

    n = len(pairs)

    cats = [check_answer(str(t).strip(), a or "") for t, a in pairs]

    k_c = sum(c == "exact match" for c in cats)

    k_p = sum(c in ("exact match", "partial match code") for c in cats)

    k_i = sum(c == "invalid answer" for c in cats)

    return {"n": n, "correct": k_c, "partial": k_p, "invalid": k_i,

            "acc": round(k_c / n, 4) if n else 0.0, "acc_ci": clopper_pearson(k_c, n),

            "pacc": round(k_p / n, 4) if n else 0.0, "pacc_ci": clopper_pearson(k_p, n),

            "inv": round(k_i / n, 4) if n else 0.0, "inv_ci": clopper_pearson(k_i, n),

            "f1": f1_with_ci(f1_items(pairs))}

def summary_row(ident: list, s: dict) -> list:

    row = ident + [s["n"], s["correct"], s["acc"], *s["acc_ci"], s["partial"], s["pacc"], *s["pacc_ci"],

                   s["invalid"], s["inv"], *s["inv_ci"]]

    for k in F1_NAMES:

        row += list(s["f1"][k])

    return row

# =====================================================================

# Tumordiagnose aus der letzten Frage (wie in build_glmm_table.py)

# =====================================================================

DIAGNOSIS_PATTERN = re.compile(r'Tumordiagnose\s*["„“]([\s\S]*?)["“”]\s*\?')
ICDO_LABEL_PATTERN = re.compile(r'Label\s*["„“]([\s\S]*?)["“”]\s*\?', re.IGNORECASE)

def extract_diagnosis(question: str) -> Optional[str]:

    m = DIAGNOSIS_PATTERN.search(question or "")
    if not m and CODING == "ICDO":
        m = ICDO_LABEL_PATTERN.search(question or "")

    if not m:

        return None

    d = nfc(m.group(1).strip())

    return d or None

def entry_pair(entry: dict) -> Tuple[Optional[str], str]:

    """(Tumordiagnose, normalisierter ICD-Code) eines Antworteintrags."""

    qa = entry.get("qa") or []

    question = qa[-1].get("question", "") if qa and isinstance(qa[-1], dict) else ""

    return extract_diagnosis(question), norm_code(str(entry.get("true_answer", "")))

def top1_answer(entry: dict) -> Optional[str]:

    """Antwort des LETZTEN Beispiels vor der eigentlichen Frage (= Top-1 des Embedding-Modells).

    None, wenn es kein Beispiel / keine Antwort gibt."""

    qa = entry.get("qa") or []

    if len(qa) < 2 or not isinstance(qa[-2], dict) or qa[-2].get("answer") is None:

        return None

    return str(qa[-2]["answer"])

def short(d: str, gt: str) -> str:

    return f'"{d[:60] + ("..." if len(d) > 60 else "")}" / {gt}'

# =====================================================================

# 1) case_ids der Prompt-Tabelle laden und prüfen

# =====================================================================

def load_case_ids(path: str, errors: List[str]):

    key_to_id: Dict[Tuple[str, str, int], int] = {}

    id_to_key: Dict[int, Tuple[str, str, int]] = {}

    occ_per_pair: Dict[Tuple[str, str], List[int]] = defaultdict(list)

    n_identical: Dict[Tuple[str, str], int] = {}

    with open(path, encoding="utf-8-sig", newline="") as f:

        reader = csv.DictReader(f, delimiter=CSV_SEP)

        need = {"case_id", "ground_truth", "diagnosis", "occurrence"}

        if not reader.fieldnames or not need.issubset(reader.fieldnames):

            errors.append(f"{path}: Spalten {sorted(need)} erwartet, gefunden {reader.fieldnames}")

            return key_to_id, id_to_key

        for line, row in enumerate(reader, 2):

            try:

                cid, occ = int(row["case_id"]), int(row["occurrence"])

            except (TypeError, ValueError):

                errors.append(f"case_ids, Zeile {line}: case_id/occurrence keine Zahl")

                continue

            d, gt = nfc(row["diagnosis"].strip()), norm_code(row["ground_truth"])

            key = (d, gt, occ)

            if cid in id_to_key:

                errors.append(f"case_ids, Zeile {line}: case_id {cid} doppelt")

            if key in key_to_id:

                errors.append(f"case_ids, Zeile {line}: {short(d, gt)} occurrence {occ} doppelt")

            key_to_id[key], id_to_key[cid] = cid, key

            occ_per_pair[(d, gt)].append(occ)

            if row.get("n_identical"):

                n_identical[(d, gt)] = int(row["n_identical"])

    for pair, occs in occ_per_pair.items():

        if sorted(occs) != list(range(1, len(occs) + 1)):

            errors.append(f"case_ids: occurrence für {short(*pair)} nicht lückenlos: {sorted(occs)}")

        if pair in n_identical and n_identical[pair] != len(occs):

            errors.append(f"case_ids: n_identical für {short(*pair)} = {n_identical[pair]}, "

                          f"aber {len(occs)} Zeilen")

    if EXPECTED_CASES and len(id_to_key) != EXPECTED_CASES:

        errors.append(f"case_ids: {len(id_to_key)} statt {EXPECTED_CASES} Fälle")

    return key_to_id, id_to_key

# =====================================================================

# 2) Ordner durchsuchen

# =====================================================================

def canonical(name: str) -> str:

    """Gleicher Schlüssel für 'Qwen_Qwen3-Embedding-8B' (Classifier) und 'Qwen-Qwen3-Embedding-8B' (ChromaDB)."""

    return nfc(name).replace("_", "-").lower()

def find_responses(folder: str) -> List[str]:

    found = []

    for dirpath, dirnames, filenames in os.walk(folder):

        dirnames[:] = sorted(d for d in dirnames if d not in ("timings", "results"))

        for f in sorted(filenames):

            if RESPONSE_FILENAME:

                ok = f == RESPONSE_FILENAME

            else:

                ok = bool(re.fullmatch(r"responses_epoch_\d+\.json", f)) or f == "responses.json"

            if ok:

                found.append(os.path.join(dirpath, f))

    return found

def discover(errors: List[str], notes: List[str]):

    cells: Dict[Cell, str] = {}

    names: Dict[str, Dict[str, str]] = defaultdict(dict)    # key -> {method: Name ohne Suffix}

    folders: Dict[str, Dict[str, str]] = defaultdict(dict)  # key -> {method: Ordnername}

    for method, root_rel in ROOTS.items():

        root = resolve(root_rel)

        print(f"  {method:16} {root}")

        if not os.path.isdir(root):

            errors.append(f"Wurzelordner nicht gefunden ({method}): {root}")

            continue

        suffix_re = re.compile(FOLDER_SUFFIX[method] + "$")

        for llm in sorted(os.listdir(root)):

            llm_dir = os.path.join(root, llm)

            if not os.path.isdir(llm_dir):

                continue

            if llm not in LLMS:

                notes.append(f"übersprungen (kein LLM aus LLMS): {llm_dir}")

                continue

            for variant in sorted(os.listdir(llm_dir)):

                v_dir = os.path.join(llm_dir, variant)

                if not os.path.isdir(v_dir):

                    continue

                if variant not in VARIANTS:

                    notes.append(f"übersprungen (keine Variante aus VARIANTS): {v_dir}")

                    continue

                s_dir = os.path.join(v_dir, SUBSET)

                if not os.path.isdir(s_dir):

                    errors.append(f"Ordner fehlt: {s_dir}")

                    continue

                for folder in sorted(os.listdir(s_dir)):

                    e_dir = os.path.join(s_dir, folder)

                    if not os.path.isdir(e_dir) or folder == "results":

                        continue

                    m = suffix_re.search(folder)

                    if not m:

                        notes.append(f"übersprungen (Ordnername passt nicht zu {method}): {e_dir}")

                        continue

                    name = folder[:m.start()]

                    key = canonical(name)

                    if key == "word2vec" and method == "classification":
                        notes.append(f"Word2Vec-Classifier ignoriert: {e_dir}")
                        continue

                    cell: Cell = (key, method, llm, VARIANTS[variant])

                    found = find_responses(e_dir)

                    if len(found) != 1:

                        errors.append(f"{len(found)} Antwortdateien statt genau 1 in {e_dir}"

                                      + (": " + ", ".join(os.path.relpath(p, e_dir) for p in found) if found else ""))

                        continue

                    if cell in cells:

                        errors.append(f"Kombination doppelt: {name} | {method} | {llm} | {variant}")

                        continue

                    if names[key].get(method, name) != name:

                        errors.append(f"Zwei Ordnernamen für dasselbe Embedding ({method}): "

                                      f"{names[key][method]} / {name}")

                    cells[cell] = found[0]

                    names[key][method] = name

                    folders[key][method] = folder

    # Word2Vec liegt ausserhalb der regulaeren ChromaDB/Classifier-Struktur.
    root = resolve(CONFIG[CODING]["word2vec"])
    suffix = re.compile(r"^Word2Vec" + FOLDER_SUFFIX["semantic_search"] + "$", re.IGNORECASE)
    for llm in WORD2VEC_LLMS:
        for variant in WORD2VEC_VARIANTS:
            s_dir = os.path.join(root, llm, variant, SUBSET)
            if not os.path.isdir(s_dir):
                errors.append(f"Word2Vec: Ordner fehlt: {s_dir}")
                continue
            matches = [d for d in sorted(os.listdir(s_dir))
                       if suffix.fullmatch(d) and os.path.isdir(os.path.join(s_dir, d))]
            found = [p for d in matches for p in find_responses(os.path.join(s_dir, d))]
            if len(found) != 1:
                errors.append(f"Word2Vec: {len(found)} Antwortdateien statt 1 in {s_dir} ({CODING})")
                continue
            cell = ("word2vec", "semantic_search", llm, VARIANTS[variant])
            if cell in cells:
                errors.append(f"Word2Vec: Kombination doppelt: {cell}")
                continue
            cells[cell] = found[0]
            names["word2vec"]["semantic_search"] = "Word2Vec"
            folders["word2vec"]["semantic_search"] = matches[0]
    return cells, names, folders

def display_name(n: Dict[str, str]) -> str:

    """Hugging-Face-Schreibweise 'org/modell' aus dem Classifier-Ordner (dort trennt '_')."""

    if "classification" in n and "_" in n["classification"]:

        return n["classification"].replace("_", "/", 1)

    return n.get("classification") or n.get("semantic_search")

# =====================================================================

# 4) Unabhängige Kontrolle der geschriebenen Tabelle

# =====================================================================

def verify(csv_path: str, provenance: List[Tuple[str, int]], id_to_key, n_cells: int) -> List[str]:

    problems: List[str] = []

    with open(csv_path, encoding="utf-8", newline="") as f:

        table = list(csv.reader(f, delimiter=CSV_SEP))

    header, body = table[0], table[1:]

    if header != HEADER:

        problems.append(f"Kopfzeile {header} statt {HEADER}")

        return problems

    n_cases = len(id_to_key)

    if len(body) != n_cells * n_cases:

        problems.append(f"{len(body)} Zeilen statt {n_cells} x {n_cases} = {n_cells * n_cases}")

    if len(body) != len(provenance):

        problems.append("Zeilenzahl passt nicht zur Herkunftsliste")

        return problems

    # a) keine Kombination doppelt (nichts überschrieben), jede Zelle hat alle case_ids

    combos = Counter(tuple(r[2:7]) for r in body)

    dup = [c for c, n in combos.items() if n > 1]

    if dup:

        problems.append(f"{len(dup)} Zeilen doppelt (gleiche Kombination + case_id), z. B. {dup[0]}")

    ids_per_cell: Dict[tuple, set] = defaultdict(set)

    rows_per_case: Counter = Counter()

    for r in body:

        ids_per_cell[tuple(r[2:6])].add(int(r[6]))

        rows_per_case[int(r[6])] += 1

    if len(ids_per_cell) != n_cells:

        problems.append(f"{len(ids_per_cell)} Kombinationen in der Tabelle statt {n_cells}")

    all_ids = set(id_to_key)

    for cell, ids in ids_per_cell.items():

        if ids != all_ids:

            problems.append(f"Kombination {cell}: {len(all_ids - ids)} case_ids fehlen, "

                            f"{len(ids - all_ids)} unbekannt")

    wrong_count = [c for c in all_ids if rows_per_case[c] != n_cells]

    if wrong_count:

        problems.append(f"{len(wrong_count)} case_ids nicht genau {n_cells}-mal, z. B. case_id {wrong_count[0]}: "

                        f"{rows_per_case[wrong_count[0]]}-mal")

    # b) jede Zeile gegen den Originaleintrag (neu von der Platte gelesen)

    cache: Dict[str, list] = {}

    used: Dict[str, set] = defaultdict(set)

    pairs_per_case: Dict[int, set] = defaultdict(set)

    n_content = n_score = n_reuse = n_valid = 0

    for r, (src, pos) in zip(body, provenance):

        if src not in cache:

            with open(src, encoding="utf-8") as f:

                cache[src] = json.load(f)

        if pos in used[src]:

            n_reuse += 1

        used[src].add(pos)

        entry = cache[src][pos - 1]

        d, gt = entry_pair(entry)

        cid = int(r[6])

        pairs_per_case[cid].add((d, gt))

        if (d, gt) != id_to_key[cid][:2]:

            n_content += 1

            if n_content <= 3:

                problems.append(f"case_id {cid} in {src} (Eintrag {pos}): Datei hat {short(d or '?', gt)}, "

                                f"case_ids-Datei sagt {short(*id_to_key[cid][:2])}")

        if (int(r[0]), int(r[1])) != scores(str(entry.get("true_answer", "")), entry.get("generated_answer")):

            n_score += 1

        if r[7] != validity(str(entry.get("true_answer", "")), entry.get("generated_answer")):

            n_valid += 1

    if n_content > 3:

        problems.append(f"... insgesamt {n_content} Zeilen mit falscher Diagnose/Code")

    if n_score:

        problems.append(f"{n_score} Zeilen mit falschem correct/partial_correct")

    if n_valid:

        problems.append(f"{n_valid} Zeilen mit falscher validity")

    if n_reuse:

        problems.append(f"{n_reuse} Einträge doppelt verwendet")

    for src, data in cache.items():

        if len(used[src]) != len(data):

            problems.append(f"{src}: {len(data) - len(used[src])} Einträge nicht verwendet")

    inconsistent = [c for c, p in pairs_per_case.items() if len(p) != 1]

    if inconsistent:

        problems.append(f"{len(inconsistent)} case_ids gehören in verschiedenen Dateien zu "

                        f"verschiedenen Diagnosen, z. B. case_id {inconsistent[0]}")

    return problems

def f1_check(items, mode: str) -> Tuple[float, float]:

    """Zweitberechnung von Macro-/Weighted-F1 mit anderem Rechenweg (Zählen statt Schleife über alle

    Klassen) – muss exakt dasselbe ergeben wie compute_f1_per_class."""

    gk, pk = ("gt_code", "pred_code") if mode == "exact" else ("gt_base", "pred_base")

    items = [it for it in items if it.get(gk)]

    if not items:

        return 0.0, 0.0

    support = Counter(it[gk] for it in items)

    tp = Counter(it[gk] for it in items if it[pk] == it[gk])

    predicted = Counter(it[pk] for it in items if it[pk] is not None)

    f1 = {}

    for c in sorted(support):

        p = tp[c] / predicted[c] if predicted[c] else 0.0

        r = tp[c] / support[c]

        f1[c] = round(2 * p * r / (p + r), 6) if p + r > 0 else 0.0

    macro = sum(f1.values()) / len(f1)

    weighted = sum(f1[c] * support[c] for c in f1) / sum(support.values())

    return round(macro, 6), round(weighted, 6)

def independent_stats(pairs) -> Dict[str, Tuple[float, float]]:

    """{Spalte: (Erwartungswert, Toleranz)} für eine Übersichtszeile, neu aus den Rohdaten berechnet."""

    n = len(pairs)

    cnt = Counter(check_answer(str(t).strip(), a or "") for t, a in pairs)

    kc, ki = cnt["exact match"], cnt["invalid answer"]

    kp = kc + cnt["partial match code"]

    exp = {"n": (n, 0), "correct": (kc, 0), "partial_correct": (kp, 0), "invalid": (ki, 0)}

    for name, k in (("accuracy", kc), ("partial_accuracy", kp), ("invalid_rate", ki)):

        lo, hi = clopper_pearson_bisect(k, n)

        exp[name] = (k / n if n else 0.0, 5.1e-5)                     # geschrieben auf 4 Stellen gerundet

        exp[name + "_ci_low"], exp[name + "_ci_high"] = (lo, 1.5e-4), (hi, 1.5e-4)

    items = f1_items(pairs)

    for mode in ("exact", "partial"):

        m, w = f1_check(items, mode)

        exp[f"f1_{mode}_macro"], exp[f"f1_{mode}_weighted"] = (m, 1e-9), (w, 1e-9)

    return exp

def verify_summary(csv_path: str, specs: List[Tuple[list, List[str], bool]]) -> List[str]:

    """Jede Zeile der geschriebenen Übersicht aus den Originaldateien neu berechnen und vergleichen."""

    problems: List[str] = []

    with open(csv_path, encoding="utf-8-sig", newline="") as f:

        table = list(csv.reader(f, delimiter=CSV_SEP))

    if table[0] != SUMMARY_HEADER:

        return [f"Übersicht: Kopfzeile {table[0]} statt {SUMMARY_HEADER}"]

    body = table[1:]

    if len(body) != len(specs):

        return [f"Übersicht: {len(body)} Zeilen statt {len(specs)}"]

    col = {c: i for i, c in enumerate(SUMMARY_HEADER)}

    cache: Dict[str, list] = {}

    for r, (ident, sources, emb_only) in zip(body, specs):

        label = " | ".join(str(x) for x in ident[1:5])

        if r[:5] != [str(x) for x in ident]:

            problems.append(f"Übersicht: Zeile {r[:5]} statt {ident}")

            continue

        results = []

        for src in sources:

            if src not in cache:

                with open(src, encoding="utf-8") as f:

                    cache[src] = json.load(f)

            results.append(independent_stats(

                [(e.get("true_answer", ""), top1_answer(e) if emb_only else e.get("generated_answer"))

                 for e in cache[src]]))

        if any(x != results[0] for x in results[1:]):

            problems.append(f"Übersicht {label}: die {len(sources)} Dateien liefern unterschiedliche Werte")

            continue

        for name, (value, tol) in results[0].items():

            try:

                ok = abs(float(r[col[name]]) - value) <= tol + 1e-12

            except ValueError:

                ok = False

            if not ok:

                problems.append(f"Übersicht {label}: {name} = {r[col[name]]}, neu berechnet {value}")

        for name in F1_NAMES:

            lo, hi = r[col[name + "_ci_low"]], r[col[name + "_ci_high"]]

            if F1_BOOTSTRAP > 0 and not (0.0 <= float(lo) <= float(hi) <= 1.0):

                problems.append(f"Übersicht {label}: {name}-KI [{lo}, {hi}] ungültig")

    return problems

# =====================================================================

# Hauptprogramm

# =====================================================================

def main() -> None:

    errors: List[str] = []

    notes: List[str] = []

    # ---- case_ids ----

    case_path = resolve(CASE_IDS_FILE)

    print(f"case_ids aus Prompt-Tabelle: {case_path}")

    if not os.path.isfile(case_path):

        print("❌ Datei nicht gefunden. CASE_IDS_FILE oben anpassen.")

        return

    key_to_id, id_to_key = load_case_ids(case_path, errors)

    print(f"  {len(id_to_key)} case_ids geladen")

    if errors:

        return finish_with_errors(errors, notes)

    # ---- Ordner ----

    print("\nWurzelordner:")

    cells, names, folders = discover(errors, notes)

    emb_keys = sorted(names, key=lambda k: display_name(names[k]).lower())

    print(f"\nGefundene Embedding-Modelle: {len(emb_keys)} (erwartet: {EXPECTED_EMBEDDINGS} + Word2Vec)")

    for k in emb_keys:

        print(f"  {display_name(names[k]):55} semantic_search: {'ja' if 'semantic_search' in names[k] else 'NEIN'}"

              f" | classification: {'ja' if 'classification' in names[k] else ('nicht vorgesehen' if k == 'word2vec' else 'NEIN')}")

    if EXPECTED_EMBEDDINGS and len(set(emb_keys) - {"word2vec"}) != EXPECTED_EMBEDDINGS:

        errors.append(f"{len(set(emb_keys) - {'word2vec'})} statt {EXPECTED_EMBEDDINGS} regulaere Embedding-Modelle "

                      f"(unterschiedliche Schreibweise zwischen ChromaDB und Classifier?)")

    expected_cells = [(k, m, l, v) for k in emb_keys if k != "word2vec" for m in ROOTS for l in LLMS for v in sorted(VARIANTS.values())]
    expected_cells += [("word2vec", "semantic_search", l, VARIANTS[v])
                       for l in WORD2VEC_LLMS for v in WORD2VEC_VARIANTS]

    extra = set(cells) - set(expected_cells)
    for c in sorted(extra):
        errors.append(f"Unerwartete Kombination: {c}")
    missing = [c for c in expected_cells if c not in cells]

    for k, m, l, v in missing:

        errors.append(f"Kombination fehlt: {display_name(names[k]) if k in names else k} | {m} | {l} | {'peft' if v else 'base'}")

    print(f"Kombinationen: {len(cells)} gefunden, {len(expected_cells)} erwartet")

    if errors:

        return finish_with_errors(errors, notes)

    emb_id = {k: i for i, k in enumerate(emb_keys, 1)}

    # ---- 3) Einlesen und case_id zuordnen ----

    print("\nLese Antwortdateien:")

    records = []   # (sort_key, row, provenance)

    cell_pairs: Dict[Cell, Dict[int, Tuple[str, Optional[str], Optional[str]]]] = {}  # case_id -> (GT, LLM, Top-1)

    for cell in sorted(cells, key=lambda c: (emb_id[c[0]], c[1], c[2], c[3])):

        key, method, llm, ft = cell

        path = cells[cell]

        with open(path, encoding="utf-8") as f:

            data = json.load(f)

        label = f"{emb_id[key]:>2} {display_name(names[key])[:40]:40} | {method:15} | {llm:13} | {'peft' if ft else 'base'}"

        problems = []

        if EXPECTED_CASES and len(data) != EXPECTED_CASES:

            problems.append(f"{len(data)} statt {EXPECTED_CASES} Einträge")

        seen: Counter = Counter()

        ids_here: List[int] = []

        unknown: List[Tuple[str, str, int]] = []

        n_no_diag = 0

        n_correct = n_partial = n_invalid = 0

        per_case: Dict[int, Tuple[str, Optional[str], Optional[str]]] = {}

        for pos, entry in enumerate(data, 1):

            d, gt = entry_pair(entry)

            if d is None or not gt:

                n_no_diag += 1

                continue

            seen[(d, gt)] += 1

            k3 = (d, gt, seen[(d, gt)])

            cid = key_to_id.get(k3)

            if cid is None:

                unknown.append(k3)

                continue

            c, p = scores(str(entry.get("true_answer", "")), entry.get("generated_answer"))

            v = validity(str(entry.get("true_answer", "")), entry.get("generated_answer"))

            n_correct += c

            n_partial += p

            n_invalid += v == "invalid"

            ids_here.append(cid)

            per_case[cid] = (entry.get("true_answer", ""), entry.get("generated_answer"), top1_answer(entry))

            records.append(((emb_id[key], method, llm, ft, cid),

                            [c, p, emb_id[key], method, llm, ft, cid, v], (path, pos)))

        if n_no_diag:

            problems.append(f"{n_no_diag} Einträge ohne Tumordiagnose/Code")

        if unknown:

            problems.append(f"{len(unknown)} Einträge nicht in der case_ids-Datei, z. B. {short(*unknown[0][:2])}"

                            + (f" (Vorkommen {unknown[0][2]})" if unknown[0][2] > 1 else ""))

        dup_ids = [i for i, n in Counter(ids_here).items() if n > 1]

        if dup_ids:

            problems.append(f"{len(dup_ids)} case_ids doppelt")

        miss_ids = sorted(set(id_to_key) - set(ids_here))

        if miss_ids:

            problems.append(f"{len(miss_ids)} case_ids fehlen, z. B. {miss_ids[0]} = {short(*id_to_key[miss_ids[0]][:2])}")

        n = len(ids_here)

        acc = n_correct / n if n else 0.0

        pacc = n_partial / n if n else 0.0

        acc_lo, acc_hi = clopper_pearson(n_correct, n)

        pacc_lo, pacc_hi = clopper_pearson(n_partial, n)

        print(f"  {label}: {len(data)} Einträge, Acc {acc:6.1%} [{acc_lo:.1%}–{acc_hi:.1%}], "

              f"Partial {pacc:6.1%} [{pacc_lo:.1%}–{pacc_hi:.1%}], "

              f"Invalid {(n_invalid / n if n else 0.0):6.1%} ({n_invalid}) -> "

              + ("OK" if not problems else "⚠️ " + "; ".join(problems)))

        errors.extend(f"{label.strip()}: {p}" for p in problems)

        cell_pairs[cell] = per_case

    # ---- 5) embedding_only: Top-1 (letztes Beispiel) muss in allen 4 Dateien gleich sein ----

    groups: Dict[Tuple[str, str], List[Cell]] = defaultdict(list)   # (Embedding, Verfahren) -> 4 Dateien

    for cell in sorted(cell_pairs, key=lambda c: (c[2], c[3])):

        groups[cell[:2]].append(cell)

    for (key, method), group in groups.items():

        name = f"{display_name(names[key])} | {method}"

        no_top1 = sorted(cid for g in group for cid, v in cell_pairs[g].items() if v[2] is None)

        if no_top1:

            errors.append(f"{name}: {len(no_top1)} Einträge ohne letztes Beispiel mit Antwort, "

                          f"z. B. case_id {no_top1[0]}")

            continue

        # je (Tumordiagnose, Code) verglichen: bei Dubletten kann die Reihenfolge der identischen Einträge

        # zwischen den Dateien wechseln, daher dort die Menge der Top-1-Antworten vergleichen

        def top1_by_pair(cell: Cell) -> Dict[Tuple[str, str], List[str]]:

            out: Dict[Tuple[str, str], List[str]] = defaultdict(list)

            for cid, v in cell_pairs[cell].items():

                out[id_to_key[cid][:2]].append(v[2])

            return {p: sorted(t) for p, t in out.items()}

        ref = top1_by_pair(group[0])

        for other in group[1:]:

            oth = top1_by_pair(other)

            diff = [p for p in ref if oth.get(p) != ref[p]]

            if diff:

                p0 = diff[0]

                errors.append(f"{name}: Top-1 (letztes Beispiel) unterscheidet sich zwischen "

                              f"{group[0][2]}/{'peft' if group[0][3] else 'base'} und "

                              f"{other[2]}/{'peft' if other[3] else 'base'} bei {len(diff)} Diagnosen, "

                              f"z. B. {short(*p0)}: {ref[p0]} vs. {oth.get(p0)}")

    if errors:

        return finish_with_errors(errors, notes)

    print(f"\n✅ embedding_only: Top-1 (letztes Beispiel) je Diagnose + Code in allen vorhandenen Dateien jedes "

          f"Embeddings x Verfahrens identisch ({len(groups)} Gruppen)")

    # ---- Übersicht: je Embedding x Verfahren zuerst embedding_only, dann die 4 LLM-Kombinationen ----

    print(f"\nÜbersicht (F1 wie im Analyse-Skript; KI: Clopper-Pearson bzw. Bootstrap mit "

          f"{F1_BOOTSTRAP} Wiederholungen) – dauert etwas:")

    summary, specs = [], []      # specs: (Kennung, Quelldateien, embedding_only?) für die Kontrolle

    ci_txt = lambda t: f" [{t[1]:.3f}–{t[2]:.3f}]" if t[1] != "NA" else ""

    try:

        for (key, method), group in sorted(groups.items(),

                                           key=lambda g: (emb_id[g[0][0]], list(ROOTS).index(g[0][1]))):

            ident0 = [emb_id[key], display_name(names[key]), method]

            ref = cell_pairs[group[0]]

            rows = [(ident0 + [EMBEDDING_ONLY, "NA"], [(ref[c][0], ref[c][2]) for c in sorted(ref)],

                     [cells[g] for g in group], True)]

            for cell in group:

                pc = cell_pairs[cell]

                rows.append((ident0 + [cell[2], cell[3]], [(pc[c][0], pc[c][1]) for c in sorted(pc)],

                             [cells[cell]], False))

            for ident, pairs, sources, emb_only in rows:

                s = row_stats(pairs)

                summary.append(summary_row(ident, s))

                specs.append((ident, sources, emb_only))

                variant = "" if emb_only else (" peft" if ident[4] else " base")

                fw, fp = s["f1"]["f1_exact_weighted"], s["f1"]["f1_partial_weighted"]

                print(f"  {ident[0]:>2} {ident[1][:40]:40} | {method:15} | {ident[3] + variant:19} | "

                      f"Acc {s['acc']:6.1%} [{s['acc_ci'][0]:.1%}–{s['acc_ci'][1]:.1%}] | "

                      f"Partial {s['pacc']:6.1%} | F1w {fw[0]:.3f}{ci_txt(fw)} | F1pw {fp[0]:.3f}{ci_txt(fp)}")

    except RuntimeError as exc:

        return finish_with_errors([str(exc)], notes)

    # ---- Schreiben (erst temporär), dann unabhängige Kontrolle ----

    records.sort(key=lambda r: r[0])

    out_dir = resolve(OUTPUT_DIR)

    os.makedirs(out_dir, exist_ok=True)

    final = {

        "data": os.path.join(out_dir, f"glmm_embedding_data_{CODING}.csv"),

        "emb": os.path.join(out_dir, f"embedding_ids_{CODING}.csv"),

        "sum": os.path.join(out_dir, f"glmm_embedding_summary_{CODING}.csv"),

    }

    if WRITE_AUDIT:

        final["audit"] = os.path.join(out_dir, f"glmm_embedding_audit_{CODING}.csv")

    tmp = {k: v + ".tmp" for k, v in final.items()}

    try:

        with open(tmp["data"], "w", newline="", encoding="utf-8") as f:

            w = csv.writer(f, delimiter=CSV_SEP)

            w.writerow(HEADER)

            w.writerows(r[1] for r in records)

        with open(tmp["emb"], "w", newline="", encoding="utf-8-sig") as f:

            w = csv.writer(f, delimiter=CSV_SEP)

            w.writerow(["embedding_id", "embedding"])

            for k in emb_keys:

                w.writerow([emb_id[k], display_name(names[k])])

        with open(tmp["sum"], "w", newline="", encoding="utf-8-sig") as f:

            w = csv.writer(f, delimiter=CSV_SEP)

            w.writerow(SUMMARY_HEADER)

            w.writerows(summary)

        if WRITE_AUDIT:

            with open(tmp["audit"], "w", newline="", encoding="utf-8-sig") as f:

                w = csv.writer(f, delimiter=CSV_SEP)

                w.writerow(HEADER + ["diagnosis", "ground_truth", "source_file", "entry_position"])

                for _, row, (src, pos) in records:

                    w.writerow(row + [id_to_key[row[6]][0], id_to_key[row[6]][1], src, pos])

        print("\nKontrolle der geschriebenen Tabelle (unabhängig, gegen die Originaldateien):")

        problems = verify(tmp["data"], [r[2] for r in records], id_to_key, len(cells))

        if problems:

            for p in problems:

                print("  ❌ " + p)

            raise RuntimeError("Kontrolle fehlgeschlagen")

        n_rows = len(records)

        print(f"  ✅ {n_rows} Zeilen = {len(cells)} Kombinationen x {len(id_to_key)} case_ids")

        print("  ✅ keine Kombination doppelt, kein Eintrag doppelt verwendet, nichts überschrieben")

        print(f"  ✅ jede case_id genau {len(cells)}-mal, jede Kombination hat alle {len(id_to_key)} case_ids")

        print("  ✅ jede Zeile: Diagnose + Code im Originaleintrag = Diagnose + Code der case_id "

              "in der case_ids-Datei")

        print("  ✅ jede case_id gehört in allen Dateien zu derselben Diagnose")

        print("  ✅ correct/partial_correct/validity aus den Originalantworten neu berechnet und identisch")

        print("\nKontrolle der Übersicht (unabhängig, gegen die Originaldateien):")

        problems = verify_summary(tmp["sum"], specs)

        if problems:

            for p in problems[:20]:

                print("  ❌ " + p)

            raise RuntimeError("Kontrolle der Übersicht fehlgeschlagen")

        print(f"  ✅ {len(specs)} Zeilen = {len(groups)} embedding_only + {len(cells)} LLM-Kombinationen")

        print("  ✅ n, correct, partial_correct, invalid, Accuracy, Partial Accuracy, invalid_rate neu gezählt")

        print("  ✅ Clopper-Pearson-KIs mit eigener Bisektion nachgerechnet")

        print("  ✅ F1 exact/partial (macro + weighted) mit zweitem Rechenweg nachgerechnet und identisch")

        print("  ✅ embedding_only: alle Quelldateien liefern dieselben Werte")

        for k in tmp:

            os.replace(tmp[k], final[k])

    except Exception as exc:

        for p in tmp.values():

            if os.path.exists(p):

                os.remove(p)

        print(f"\n❌ {exc}: Es wurden KEINE Dateien geschrieben.")

        return

    print(f"\n✅ GLMM-Tabelle:        {final['data']}")

    print(f"✅ Embedding-Zuordnung: {final['emb']}")

    print(f"✅ Übersicht (alles):   {final['sum']}")

    if WRITE_AUDIT:

        print(f"✅ Herkunft je Zeile:   {final['audit']}")

    if notes:

        print("\nHinweise (übersprungene Ordner):")

        for n in notes:

            print("  - " + n)

def finish_with_errors(errors: List[str], notes: List[str]) -> None:

    print(f"\n⚠️ {len(errors)} Problem(e):")

    for e in errors[:40]:

        print("  - " + e)

    if len(errors) > 40:

        print(f"  ... und {len(errors) - 40} weitere")

    if notes:

        print("\nHinweise (übersprungene Ordner):")

        for n in notes[:20]:

            print("  - " + n)

    print("\n❌ Es wurden KEINE Dateien geschrieben.")

# =====================================================================

# Baselines OHNE Embedding-Modell: Zero-shot und Three-shot (3 zufällige Katalog-Beispiele)

# Eigene Ausgabedateien, die Embedding-Auswertung oben bleibt unverändert.

# =====================================================================

# Pfade: CONFIG[...]["baselines"] oben. Pro LLM und Variante wird gesucht in
# <Wurzelordner>/<LLM>/<LLM_base|LLM_peft>/Filtered/<Ordner, der mit dem Präfix beginnt>/ (auch Unterordner)
BASELINE_METHODS = ("zero_shot", "three_shot")

BASELINE_EMBEDDING = ("NA", "none")      # Werte für embedding_id / embedding in den Ausgabedateien

BaselineCell = Tuple[str, str, int]      # (method, llm, finetuned)


def discover_baselines(errors: List[str], notes: List[str]) -> Dict[BaselineCell, str]:

    cfg = CONFIG[CODING]

    cells: Dict[BaselineCell, str] = {}

    for method in BASELINE_METHODS:

        root, prefix = cfg["baselines"][method]

        print(f"  {method:16} {root}  (Ordner '{prefix}*')")

        if not os.path.isdir(root):

            errors.append(f"Wurzelordner nicht gefunden ({method}): {root}")

            continue

        for llm in LLMS:

            for variant, ft in VARIANTS.items():

                s_dir = os.path.join(root, llm, variant, SUBSET)

                if not os.path.isdir(s_dir):

                    errors.append(f"Ordner fehlt: {s_dir}")

                    continue

                subdirs = [d for d in sorted(os.listdir(s_dir))
                           if os.path.isdir(os.path.join(s_dir, d)) and d != "results"]

                matches = [d for d in subdirs if d.startswith(prefix)]

                for d in subdirs:

                    if d not in matches:

                        notes.append(f"übersprungen (beginnt nicht mit {prefix}): {os.path.join(s_dir, d)}")

                if len(matches) != 1:

                    errors.append(f"{len(matches)} Ordner '{prefix}*' statt genau 1 in {s_dir}"
                                  + (": " + ", ".join(matches) if matches else ""))

                    continue

                e_dir = os.path.join(s_dir, matches[0])

                found = find_responses(e_dir)     # sucht auch in Unterordnern

                if len(found) != 1:

                    errors.append(f"{len(found)} Antwortdateien statt genau 1 in {e_dir}"
                                  + (": " + ", ".join(os.path.relpath(p, e_dir) for p in found) if found else ""))

                    continue

                cells[(method, llm, ft)] = found[0]

    return cells


def assign_case_ids(data: list, key_to_id, id_to_key):

    """Ordnet jedem Antworteintrag seine case_id zu (gleiche Logik wie in main()).

    Rückgabe: (per_case {case_id: (true_answer, generated_answer)}, [(case_id, Position)], Probleme)."""

    problems: List[str] = []

    if EXPECTED_CASES and len(data) != EXPECTED_CASES:

        problems.append(f"{len(data)} statt {EXPECTED_CASES} Einträge")

    seen: Counter = Counter()

    per_case: Dict[int, Tuple[str, Optional[str]]] = {}

    positions: List[Tuple[int, int]] = []

    unknown: List[Tuple[str, str, int]] = []

    n_no_diag = 0

    for pos, entry in enumerate(data, 1):

        d, gt = entry_pair(entry)

        if d is None or not gt:

            n_no_diag += 1

            continue

        seen[(d, gt)] += 1

        k3 = (d, gt, seen[(d, gt)])

        cid = key_to_id.get(k3)

        if cid is None:

            unknown.append(k3)

            continue

        positions.append((cid, pos))

        per_case[cid] = (entry.get("true_answer", ""), entry.get("generated_answer"))

    if n_no_diag:

        problems.append(f"{n_no_diag} Einträge ohne Tumordiagnose/Code")

    if unknown:

        problems.append(f"{len(unknown)} Einträge nicht in der case_ids-Datei, z. B. {short(*unknown[0][:2])}"
                        + (f" (Vorkommen {unknown[0][2]})" if unknown[0][2] > 1 else ""))

    dup_ids = [i for i, n in Counter(c for c, _ in positions).items() if n > 1]

    if dup_ids:

        problems.append(f"{len(dup_ids)} case_ids doppelt")

    miss_ids = sorted(set(id_to_key) - set(per_case))

    if miss_ids:

        problems.append(f"{len(miss_ids)} case_ids fehlen, z. B. {miss_ids[0]} = {short(*id_to_key[miss_ids[0]][:2])}")

    return per_case, positions, problems


def main_baselines() -> None:

    errors: List[str] = []

    notes: List[str] = []

    print(f"\n----- Baselines ohne Embedding-Modell ({CODING}): {', '.join(BASELINE_METHODS)} -----")

    case_path = resolve(CASE_IDS_FILE)

    if not os.path.isfile(case_path):

        print(f"❌ case_ids-Datei nicht gefunden: {case_path}")

        return

    key_to_id, id_to_key = load_case_ids(case_path, errors)

    if errors:

        return finish_with_errors(errors, notes)

    print("Wurzelordner:")

    cells = discover_baselines(errors, notes)

    expected = [(m, l, v) for m in BASELINE_METHODS for l in LLMS for v in sorted(VARIANTS.values())]

    print(f"Kombinationen: {len(cells)} gefunden, {len(expected)} erwartet")

    if errors:

        return finish_with_errors(errors, notes)

    emb_id, emb_name = BASELINE_EMBEDDING

    method_order = list(BASELINE_METHODS)

    records, summary, specs = [], [], []

    print("\nLese Antwortdateien und berechne Kennzahlen (Bootstrap dauert etwas):")

    ci_txt = lambda t: f" [{t[1]:.3f}–{t[2]:.3f}]" if t[1] != "NA" else ""

    try:

        for cell in sorted(cells, key=lambda c: (method_order.index(c[0]), c[1], c[2])):

            method, llm, ft = cell

            path = cells[cell]

            with open(path, encoding="utf-8") as f:

                data = json.load(f)

            label = f"{method:10} | {llm:13} | {'peft' if ft else 'base'}"

            per_case, positions, problems = assign_case_ids(data, key_to_id, id_to_key)

            if problems:

                print(f"  {label}: ⚠️ " + "; ".join(problems))

                errors.extend(f"{label}: {p}" for p in problems)

                continue

            for cid, pos in positions:

                t, a = per_case[cid]

                c, p = scores(str(t), a)

                records.append(((method_order.index(method), llm, ft, cid),
                                [c, p, emb_id, method, llm, ft, cid, validity(str(t), a)], (path, pos)))

            ident = [emb_id, emb_name, method, llm, ft]

            s = row_stats([per_case[c] for c in sorted(per_case)])

            summary.append(summary_row(ident, s))

            specs.append((ident, [path], False))

            fw, fp = s["f1"]["f1_exact_weighted"], s["f1"]["f1_partial_weighted"]

            print(f"  {label}: Acc {s['acc']:6.1%} [{s['acc_ci'][0]:.1%}–{s['acc_ci'][1]:.1%}] | "
                  f"Partial {s['pacc']:6.1%} [{s['pacc_ci'][0]:.1%}–{s['pacc_ci'][1]:.1%}] | "
                  f"Invalid {s['inv']:6.1%} | F1w {fw[0]:.3f}{ci_txt(fw)} | F1pw {fp[0]:.3f}{ci_txt(fp)}")

    except RuntimeError as exc:

        return finish_with_errors([str(exc)], notes)

    if errors:

        return finish_with_errors(errors, notes)

    # ---- Schreiben (erst temporär), dann unabhängige Kontrolle wie bei den Embeddings ----

    records.sort(key=lambda r: r[0])

    out_dir = resolve(OUTPUT_DIR)

    os.makedirs(out_dir, exist_ok=True)

    final = {"data": os.path.join(out_dir, f"glmm_baseline_data_{CODING}.csv"),
             "sum": os.path.join(out_dir, f"glmm_baseline_summary_{CODING}.csv")}

    tmp = {k: v + ".tmp" for k, v in final.items()}

    try:

        with open(tmp["data"], "w", newline="", encoding="utf-8") as f:

            w = csv.writer(f, delimiter=CSV_SEP)

            w.writerow(HEADER)

            w.writerows(r[1] for r in records)

        with open(tmp["sum"], "w", newline="", encoding="utf-8-sig") as f:

            w = csv.writer(f, delimiter=CSV_SEP)

            w.writerow(SUMMARY_HEADER)

            w.writerows(summary)

        print("\nKontrolle (unabhängig, gegen die Originaldateien):")

        problems = verify(tmp["data"], [r[2] for r in records], id_to_key, len(cells))

        problems += verify_summary(tmp["sum"], specs)

        if problems:

            for p in problems[:20]:

                print("  ❌ " + p)

            raise RuntimeError("Kontrolle fehlgeschlagen")

        print(f"  ✅ {len(records)} Zeilen = {len(cells)} Kombinationen x {len(id_to_key)} case_ids, "
              f"jede Zeile gegen den Originaleintrag geprüft")

        print(f"  ✅ Übersicht ({len(summary)} Zeilen): Zählungen, Clopper-Pearson-KIs und F1 nachgerechnet")

        for k in tmp:

            os.replace(tmp[k], final[k])

    except Exception as exc:

        for p in tmp.values():

            if os.path.exists(p):

                os.remove(p)

        print(f"\n❌ {exc}: Es wurden KEINE Baseline-Dateien geschrieben.")

        return

    print(f"\n✅ Baseline GLMM-Tabelle: {final['data']}")

    print(f"✅ Baseline Übersicht:    {final['sum']}")

    if notes:

        print("\nHinweise (übersprungene Ordner):")

        for n in notes[:20]:

            print("  - " + n)


if __name__ == "__main__":

    for coding in CONFIG:
        configure(coding)
        print(f"\n===== {coding} =====")
        main()
        main_baselines()