"""
Erstellt aus den gespeicherten Modellantworten eine GLMM-Tabelle (CSV mit ";").

Einfach direkt starten (z. B. in VS Code mit "Run Python File"), keine Argumente nötig.
Alle Pfade unten sind RELATIV ZUM ORDNER, IN DEM DIESES SKRIPT LIEGT.

Erwartete Ordnerstruktur (so wie in prompt_formats/answers):
    answers/
        <Promptart>/
            <LLM>/                      z. B. Llama-3.1-8B, Llama-3.3-70B
                <Promptart>/
                    responses_epoch_0.json
                    timings/            (wird ignoriert)

Ergebnis (alle Dateien mit Trennzeichen ";"):
    1) glmm_data_<FILTER>.csv    correct;partial_correct;llm;prompt_id;case_id;validity
                                 (invalide Antworten sind enthalten: correct = partial_correct = 0;
                                  validity = "valid" oder "invalid")
    2) case_ids_<FILTER>.csv     case_id;ground_truth;diagnosis;occurrence;n_identical
    3) prompt_ids_<FILTER>.csv   prompt_id;prompt
    4) duplicates_<FILTER>.csv   Kombinationen (Diagnose, ICD-Code), die mehrfach vorkommen
    5) glmm_summary_<FILTER>.csv Accuracy + Partial Accuracy je Promptart x LLM mit 95-%-Clopper-
                                 Pearson-Intervall (n = alle Fälle, invalide Antworten = falsch),
                                 dazu Anzahl invalider Antworten und invalid_rate = invalid / n

INVALIDE ANTWORT: leere Antwort oder keine gültige Code-Angabe in der Modellantwort
                  (gleiche Bewertung wie im Analyse-Skript). Sie zählt als falsch.

WIE EIN FALL ERKANNT WIRD:
    - Tumordiagnose: Text in "..." nach "Tumordiagnose" in der LETZTEN Frage
                     (Beispiele davor und Anweisungen/Kandidaten danach werden ignoriert)
    - ICD-Code:      true_answer
    - occurrence:    Kommt dieselbe Kombination (Diagnose, ICD-Code) mehrfach vor,
                     wird nach Reihenfolge des Auftretens durchnummeriert (1, 2, ...).

WIE DIE case_id VERGEBEN WIRD:
    - REFERENCE_DATASETS angegeben: case_id = Zeile im Eingabedatensatz (1..2024).
      Alle angegebenen Eingabedatensätze müssen an jeder Zeile dieselbe Kombination haben.
    - sonst CASE_ID_MODE:
        "auto":     Position in den Antwortdateien, falls dort überall gleich, sonst "text"
        "position": Position erzwingen (Abbruch, wenn Reihenfolge abweicht)
        "text":     sortiert nach (Diagnose, ICD-Code, occurrence)
    Die Zuordnung der Fälle zwischen den Dateien läuft IMMER über den Inhalt
    (Diagnose + ICD-Code), nicht über die Position.

correct = 1 nur bei exaktem Treffer; falsche UND invalide Antworten = 0.
Schlägt eine Prüfung fehl, werden (bei STRICT = True) keine CSVs geschrieben.
"""

import os
import re
import csv
import json
import math
from collections import Counter
from typing import Dict, List, Optional, Tuple

# =====================================================================
# EINSTELLUNGEN – hier anpassen (relativ zum Ordner dieses Skripts)
# =====================================================================
INPUT_DIR = "answers"           # Ordner mit den Promptart-Ordnern
OUTPUT_DIR = "glmm"             # hierhin werden die CSVs geschrieben
PROMPT_FILTER = "ICD10"         # nur Promptarten mit diesem Text im Ordnernamen (None = alle)
EXPECTED_CASES = 2024           # erwartete Anzahl Einträge pro Datei
STRICT = True                   # True: bei Fehlern in der Prüfung KEINE CSVs schreiben
CSV_SEP = ";"
CI_LEVEL = 0.95                 # Clopper-Pearson-Konfidenzniveau (Übersichtsdatei)
CASE_ID_MODE = "auto"           # "auto" | "position" | "text" (nur ohne REFERENCE_DATASETS)

# OPTIONAL: Eingabedatensätze (JSONs mit "questions"), aus denen generiert wurde.
# Dann ist case_id = Zeile im ersten Datensatz. Beispiel:
# REFERENCE_DATASETS = ["../data/Neutral_Few_Shot_Prompt_Qwen3_Classifier_Predictions_ICD10.json",
#                       "../data/Neutral_Zero_Shot_Prompt_With_Candidates_Qwen3_Classifier_Predictions_ICD10.json"]
REFERENCE_DATASETS: List[str] = []

# ZUSÄTZLICHE Antwortdateien außerhalb von INPUT_DIR (werden IMMER mitgenommen, unabhängig
# von PROMPT_FILTER). "prompt" = Name der Promptart in der Tabelle, "llm" = LLM-Name.
# Pfade relativ zum Ordner dieses Skripts (hier: /home/alic/LLIT-RAG/prompt_formats).
_RAG = "Qwen_Qwen3-Embedding-8B_classifier_predictions_2_ICD10_shots_questions_2"
EXTRA_FILES: List[Dict[str, str]] = [
    {"prompt": _RAG, "llm": "Llama-3.1-8B",
     "path": f"../ICD10/Classifier/Tumordiagnose/Prompt_check/Llama-3.1-8B/LLM_base/Filtered/"
             f"{_RAG}/Llama-3.1-8B/{_RAG}/responses_epoch_0.json"},
    {"prompt": _RAG, "llm": "Llama-3.3-70B",
     "path": f"../ICD10/Classifier/Tumordiagnose/Prompt_check/Llama-3.3-70B/LLM_base/Filtered/"
             f"{_RAG}/Llama-3.3-70B/{_RAG}/responses_epoch_0.json"},
]

Key = Tuple[str, str]           # (Tumordiagnose, ICD-Code)
Case = Tuple[str, str, int]     # (Tumordiagnose, ICD-Code, occurrence)


# =====================================================================
# Pfade relativ zum Skript
# =====================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(SCRIPT_DIR, path))


# =====================================================================
# Bewertung (identisch zum Analyse-Skript, also wie im Paper)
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
    """exact match / partial match code / false code / false bool / invalid answer"""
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


try:
    from scipy.stats import beta as _beta
except ImportError:          # ohne scipy: exakte Berechnung per Bisektion (gleiches Ergebnis)
    _beta = None


def clopper_pearson(k: int, n: int, conf: float = CI_LEVEL) -> Tuple[float, float]:
    """Exaktes Clopper-Pearson-Intervall für k Treffer in n Versuchen (n = alle Fälle, invalid = falsch)."""
    if n <= 0:
        return 0.0, 0.0
    a = 1.0 - conf
    if _beta is not None:
        lo = 0.0 if k == 0 else float(_beta.ppf(a / 2, k, n - k + 1))
        hi = 1.0 if k == n else float(_beta.ppf(1 - a / 2, k + 1, n - k))
    else:
        # untere Grenze: P(X >= k | p) = a/2 ; obere Grenze: P(X <= k | p) = a/2
        lo = 0.0 if k == 0 else _bisect(lambda p: (1.0 - _binom_cdf(k - 1, n, p)) - a / 2)
        hi = 1.0 if k == n else _bisect(lambda p: a / 2 - _binom_cdf(k, n, p))
    return round(lo, 4), round(hi, 4)


# =====================================================================
# Schlüssel aus einem Eintrag bilden: (Tumordiagnose, ICD-Code)
# =====================================================================
# Diagnose: Text in "..." nach "Tumordiagnose" bis zum ersten schließenden " vor einem "?"
DIAGNOSIS_PATTERN = re.compile(r'Tumordiagnose\s*["„“]([\s\S]*?)["“”]\s*\?')


def extract_diagnosis(question: str) -> Optional[str]:
    m = DIAGNOSIS_PATTERN.search(question or "")
    if not m:
        return None
    return m.group(1).strip() or None


def build_key(qa_list: List[dict], true_answer: str) -> Tuple[Optional[Key], Optional[str]]:
    """Gibt (Schlüssel, Fehlermeldung) zurück. Nur die LETZTE Frage zählt."""
    if not qa_list:
        return None, "keine Fragen (qa leer)"
    question = qa_list[-1].get("question", "")
    diagnosis = extract_diagnosis(question)
    if diagnosis is None:
        return None, f"keine Tumordiagnose in Anführungszeichen: {question[:150]!r}"
    if not str(true_answer).strip():
        return None, "true_answer/answer fehlt"
    return (diagnosis, norm_code(str(true_answer))), None


def add_occurrence(keys: List[Key]) -> List[Case]:
    """Identische Kombinationen in Reihenfolge des Auftretens durchnummerieren."""
    seen: Counter = Counter()
    out = []
    for k in keys:
        seen[k] += 1
        out.append((k[0], k[1], seen[k]))
    return out


def short(c) -> str:
    d = c[0] if len(c[0]) <= 60 else c[0][:57] + "..."
    s = f'"{d}" / {c[1]}'
    if len(c) > 2 and c[2] > 1:
        s += f" (Vorkommen {c[2]})"
    return s


# =====================================================================
# Dateien
# =====================================================================
def find_response_files(input_dir: str, prompt_filter: Optional[str]) -> List[Tuple[str, str, int, str]]:
    found = []
    for dirpath, dirnames, filenames in os.walk(input_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "timings")
        rel_parts = os.path.relpath(dirpath, input_dir).split(os.sep)
        if len(rel_parts) < 2 or rel_parts[0] == ".":
            continue
        prompt, llm = rel_parts[0], rel_parts[1]
        if prompt_filter and prompt_filter not in prompt:
            continue
        for f in sorted(filenames):
            m = re.fullmatch(r"responses_epoch_(\d+)\.json", f)
            if m:
                found.append((prompt, llm, int(m.group(1)), os.path.join(dirpath, f)))
            elif f == "responses.json":
                found.append((prompt, llm, 0, os.path.join(dirpath, f)))
    return sorted(found)


def questions_of(conversation) -> List[dict]:
    """Frageliste aus einem Eintrag des Eingabedatensatzes (verschiedene Formate)."""
    if isinstance(conversation, dict) and "questions" in conversation:
        return conversation["questions"]
    if isinstance(conversation, dict):
        return [conversation]
    if (isinstance(conversation, list) and len(conversation) == 1
            and isinstance(conversation[0], dict) and "questions" in conversation[0]):
        return conversation[0]["questions"]
    return conversation if isinstance(conversation, list) else []


def write_csv(path: str, header: List[str], rows: List[List], excel: bool = False) -> None:
    with open(path, "w", newline="", encoding="utf-8-sig" if excel else "utf-8") as f:
        w = csv.writer(f, delimiter=CSV_SEP)
        w.writerow(header)
        w.writerows(rows)


def _print_errors(errors: List[str]) -> None:
    if not errors:
        return
    print(f"\n⚠️ {len(errors)} Problem(e) gefunden:")
    for e in errors[:30]:
        print("  - " + e)
    if len(errors) > 30:
        print(f"  ... und {len(errors) - 30} weitere")


# =====================================================================
# Hauptprogramm
# =====================================================================
def main() -> None:
    input_dir = resolve(INPUT_DIR)
    output_dir = resolve(OUTPUT_DIR)
    suffix = PROMPT_FILTER if PROMPT_FILTER else "all"

    print(f"Eingabeordner: {input_dir}")
    print(f"Ausgabeordner: {output_dir}")
    print(f"Filter:        {PROMPT_FILTER}\n")

    if not os.path.isdir(input_dir):
        print(f"❌ Eingabeordner nicht gefunden: {input_dir}\n   INPUT_DIR oben im Skript anpassen.")
        return
    files = find_response_files(input_dir, PROMPT_FILTER)

    # Zusätzliche Dateien außerhalb von INPUT_DIR
    for extra in EXTRA_FILES:
        path = resolve(extra["path"])
        if not os.path.isfile(path):
            print(f"❌ Zusätzliche Datei nicht gefunden:\n   {path}\n   Pfad in EXTRA_FILES prüfen.")
            return
        m = re.search(r"responses_epoch_(\d+)\.json$", path)
        epoch = int(m.group(1)) if m else 0
        if any((p, l, e) == (extra["prompt"], extra["llm"], epoch) for p, l, e, _ in files):
            print(f"❌ Promptart/LLM doppelt: {extra['prompt']} | {extra['llm']} (EXTRA_FILES prüfen).")
            return
        files.append((extra["prompt"], extra["llm"], epoch, path))
        print(f"+ Zusätzliche Datei: {extra['prompt']} | {extra['llm']}\n  {path}")
    if EXTRA_FILES:
        print()

    if not files:
        print("❌ Keine responses_epoch_*.json gefunden. INPUT_DIR und PROMPT_FILTER prüfen.")
        return

    errors: List[str] = []

    # ---------- 1) Antwortdateien einlesen ----------
    rows: List[Dict] = []
    keys_per_file: Dict[Tuple[str, str, int], List[Key]] = {}
    for prompt, llm, epoch, path in files:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        print(f"Lese {prompt} | {llm} | {os.path.basename(path)}: {len(data)} Einträge")
        keys: List[Key] = []
        file_rows: List[Dict] = []
        n_err = 0
        for pos, entry in enumerate(data, 1):
            true_answer = str(entry.get("true_answer", "")).strip()
            key, err = build_key(entry.get("qa", []), true_answer)
            if err:
                n_err += 1
                if n_err <= 3:
                    errors.append(f"{prompt} | {llm}, Eintrag {pos}: {err}")
                continue
            keys.append(key)
            category = check_answer(true_answer, entry.get("generated_answer", "") or "")
            file_rows.append({
                "prompt": prompt, "llm": llm, "epoch": epoch, "pos": pos,
                "correct": int(category == "exact match"),
                "partial_correct": int(category in ("exact match", "partial match code")),
                "invalid": int(category == "invalid answer"),
            })
        if n_err > 3:
            errors.append(f"{prompt} | {llm}: ... insgesamt {n_err} Einträge ohne gültigen Schlüssel")
        for r, c in zip(file_rows, add_occurrence(keys)):
            r["case"] = c
        rows.extend(file_rows)
        keys_per_file[(prompt, llm, epoch)] = keys

    if not rows:
        print("❌ Keine auswertbaren Einträge gefunden.")
        _print_errors(errors)
        return

    # ---------- 2) Prüfungen ----------
    ref_file = sorted(keys_per_file)[0]
    ref_cases = set(add_occurrence(keys_per_file[ref_file]))

    print("\nPrüfung je Promptart x LLM (gleiche Fälle wie in allen anderen Dateien?):")
    all_cases_union = {r["case"] for r in rows}
    for fk, keys in sorted(keys_per_file.items()):
        cases = set(add_occurrence(keys))
        problems = []
        if EXPECTED_CASES and len(keys) != EXPECTED_CASES:
            problems.append(f"{len(keys)} statt {EXPECTED_CASES} Einträge")
        missing = all_cases_union - cases
        if missing:
            problems.append(f"{len(missing)} Fall/Fälle fehlen gegenüber anderen Dateien, "
                            f"z. B. {short(sorted(missing)[0])}")
        status = "OK" if not problems else "⚠️ " + "; ".join(problems)
        print(f"  {fk[0]} | {fk[1]}: {len(keys)} Einträge -> {status}")
        errors.extend(f"{fk[0]} | {fk[1]}: {p}" for p in problems)

    # Statistik zu Dubletten
    ref_keys = keys_per_file[ref_file]
    n_key = Counter(ref_keys)
    key_dups = {k: n for k, n in n_key.items() if n > 1}
    print(f"\nEinträge pro Datei:                {len(ref_keys)}")
    print(f"Verschiedene Diagnosetexte:        {len({d for d, _ in ref_keys})}")
    print(f"Verschiedene (Diagnose, ICD-Code): {len(n_key)}")
    if key_dups:
        print(f"\nDubletten (gleiche Diagnose + gleicher Code): {len(key_dups)} Kombinationen, "
              f"{sum(n - 1 for n in key_dups.values())} zusätzliche Einträge")
        print("   -> occurrence 1, 2, ... (Liste in duplicates_*.csv)")
        for k, n in list(sorted(key_dups.items()))[:5]:
            print(f"   {n}x {short(k)}")

    # Reihenfolge in den Antwortdateien
    ref_seq = keys_per_file[ref_file]
    ref_pos = [r["pos"] for r in rows if (r["prompt"], r["llm"], r["epoch"]) == ref_file]
    same_order = True
    print(f"\nReihenfolge in den Antwortdateien (Referenz: {ref_file[0]} | {ref_file[1]}):")
    for fk, keys in sorted(keys_per_file.items()):
        pos = [r["pos"] for r in rows if (r["prompt"], r["llm"], r["epoch"]) == fk]
        if keys == ref_seq and pos == ref_pos:
            print(f"  {fk[0]} | {fk[1]}: ✅ gleiche Reihenfolge")
        else:
            same_order = False
            n_same = sum(a == b for a, b in zip(keys, ref_seq))
            print(f"  {fk[0]} | {fk[1]}: ❌ andere Reihenfolge ({n_same}/{len(ref_seq)} Positionen gleich)")

    # OPTIONAL: Eingabedatensätze
    use_reference = bool(REFERENCE_DATASETS)
    ref_row_of: Dict[Case, int] = {}
    if use_reference:
        print("\nEingabedatensätze:")
        ref_lists = []
        for p in REFERENCE_DATASETS:
            path = resolve(p)
            if not os.path.exists(path):
                errors.append(f"Eingabedatensatz nicht gefunden: {path}")
                continue
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            keys, n_err = [], 0
            for row, conv in enumerate(data, 1):
                ql = questions_of(conv)
                key, err = build_key(ql, ql[-1].get("answer", "") if ql else "")
                if err:
                    n_err += 1
                    if n_err <= 3:
                        errors.append(f"{os.path.basename(path)}, Zeile {row}: {err}")
                keys.append(key)
            if EXPECTED_CASES and len(keys) != EXPECTED_CASES:
                errors.append(f"{os.path.basename(path)}: {len(keys)} statt {EXPECTED_CASES} Zeilen")
            ref_lists.append((path, keys))
        if ref_lists:
            base_path, base = ref_lists[0]
            for path, keys in ref_lists:
                if keys == base:
                    print(f"  {os.path.basename(path)}: ✅ an jeder Zeile gleiche Diagnose + Code")
                else:
                    n_same = sum(a == b for a, b in zip(keys, base))
                    first = next((i for i, (a, b) in enumerate(zip(keys, base)) if a != b), None)
                    ex = (f", erste Abweichung Zeile {first + 1}: {short(keys[first])} statt "
                          f"{short(base[first])}") if first is not None and keys[first] and base[first] else ""
                    print(f"  {os.path.basename(path)}: ❌ {n_same}/{len(base)} Zeilen gleich{ex}")
                    errors.append(f"{os.path.basename(path)}: weicht von {os.path.basename(base_path)} ab{ex}")
            if all(k is not None for k in base):
                for row, case in enumerate(add_occurrence(base), 1):
                    ref_row_of[case] = row
                missing = set(ref_row_of) - ref_cases
                extra = ref_cases - set(ref_row_of)
                if missing or extra:
                    ex = short(sorted(extra)[0]) if extra else short(sorted(missing)[0])
                    errors.append(f"Antworten passen nicht zum Eingabedatensatz: {len(missing)} Fälle fehlen "
                                  f"in den Antworten, {len(extra)} sind nicht im Datensatz, z. B. {ex}")
                else:
                    print(f"  ✅ Jeder der {len(ref_row_of)} Fälle passt zu genau einer Zeile.")

    # Modus festlegen
    if use_reference:
        mode = "reference"
    elif CASE_ID_MODE == "position" or (CASE_ID_MODE == "auto" and same_order):
        mode = "position"
        if not same_order:
            errors.append("CASE_ID_MODE = 'position', aber die Reihenfolge ist nicht überall gleich.")
    else:
        mode = "text"
    print("\n➡️ case_id = " + {"reference": "ZEILE im Eingabedatensatz (1..N)",
                               "position": "POSITION in den Antwortdateien (1..N)",
                               "text": "sortiert nach (Diagnose, ICD-Code, occurrence)"}[mode])

    if errors:
        _print_errors(errors)
        if STRICT:
            print("\n❌ STRICT = True: Es wurden KEINE CSV-Dateien geschrieben.")
            return

    # ---------- 3) IDs vergeben ----------
    if mode == "reference":
        case_id = dict(ref_row_of)
    elif mode == "position":
        case_id = {c: p for c, p in zip(add_occurrence(ref_seq), ref_pos)}
    else:
        case_id = {c: i for i, c in enumerate(sorted(ref_cases), 1)}
    all_cases = sorted(case_id, key=lambda c: case_id[c])
    prompts = sorted({r["prompt"] for r in rows})
    prompt_id = {p: i for i, p in enumerate(prompts, 1)}

    # ---------- 4) CSVs schreiben ----------
    os.makedirs(output_dir, exist_ok=True)
    multiple_epochs = len({r["epoch"] for r in rows}) > 1
    header = ["correct", "partial_correct", "llm", "prompt_id", "case_id", "validity"]
    if multiple_epochs:
        header.append("epoch")
    data_rows = []
    for r in sorted(rows, key=lambda r: (r["llm"], prompt_id[r["prompt"]], r["epoch"], case_id[r["case"]])):
        row = [r["correct"], r["partial_correct"], r["llm"], prompt_id[r["prompt"]], case_id[r["case"]],
               "invalid" if r["invalid"] else "valid"]
        if multiple_epochs:
            row.append(r["epoch"])
        data_rows.append(row)

    glmm_path = os.path.join(output_dir, f"glmm_data_{suffix}.csv")
    case_path = os.path.join(output_dir, f"case_ids_{suffix}.csv")
    prompt_path = os.path.join(output_dir, f"prompt_ids_{suffix}.csv")
    dup_path = os.path.join(output_dir, f"duplicates_{suffix}.csv")
    summary_path = os.path.join(output_dir, f"glmm_summary_{suffix}.csv")

    # Übersicht: Accuracy + Clopper-Pearson-Intervall je Promptart x LLM (x Epoche)
    per_file: Dict[Tuple[str, str, int], List[Dict]] = {}
    for r in rows:
        per_file.setdefault((r["prompt"], r["llm"], r["epoch"]), []).append(r)
    summary_rows = []
    print(f"\nAccuracy je Promptart x LLM ({int(CI_LEVEL * 100)}-%-Clopper-Pearson-Intervall) und Invalid Rate:")
    for (prompt, llm, epoch), rs in sorted(per_file.items(), key=lambda x: (prompt_id[x[0][0]], x[0][1], x[0][2])):
        n = len(rs)
        k = sum(r["correct"] for r in rs)
        kp = sum(r["partial_correct"] for r in rs)
        ki = sum(r["invalid"] for r in rs)
        lo, hi = clopper_pearson(k, n)
        plo, phi = clopper_pearson(kp, n)
        ep = f" (Epoche {epoch})" if multiple_epochs else ""
        print(f"  {prompt_id[prompt]:>2} | {llm:13}{ep}: Acc {k / n:6.1%} [{lo:.1%}–{hi:.1%}], "
              f"Partial {kp / n:6.1%} [{plo:.1%}–{phi:.1%}], Invalid {ki / n:6.1%} ({ki})  (n = {n})")
        summary_rows.append([prompt_id[prompt], prompt, llm] + ([epoch] if multiple_epochs else [])
                            + [n, k, round(k / n, 4), lo, hi, kp, round(kp / n, 4), plo, phi,
                               ki, round(ki / n, 4)])

    write_csv(glmm_path, header, data_rows)
    write_csv(case_path, ["case_id", "ground_truth", "diagnosis", "occurrence", "n_identical"],
              [[case_id[c], c[1], c[0], c[2], n_key[(c[0], c[1])]] for c in all_cases], excel=True)
    write_csv(prompt_path, ["prompt_id", "prompt"], [[prompt_id[p], p] for p in prompts], excel=True)
    write_csv(dup_path, ["case_ids", "ground_truth", "diagnosis", "n_identical"],
              [[",".join(str(case_id[(k[0], k[1], i)]) for i in range(1, n + 1)), k[1], k[0], n]
               for k, n in sorted(key_dups.items())], excel=True)
    write_csv(summary_path, ["prompt_id", "prompt", "llm"] + (["epoch"] if multiple_epochs else [])
              + ["n", "correct", "accuracy", "accuracy_ci_low", "accuracy_ci_high",
                 "partial_correct", "partial_accuracy", "partial_accuracy_ci_low", "partial_accuracy_ci_high",
                 "invalid", "invalid_rate"],
              summary_rows, excel=True)

    print(f"\n✅ GLMM-Tabelle:          {glmm_path} ({len(data_rows)} Zeilen = "
          f"{len(all_cases)} Fälle x {len(files)} Dateien)")
    print(f"✅ case_id -> Fall:        {case_path}")
    print(f"✅ prompt_id -> Promptart: {prompt_path}")
    print(f"✅ Dubletten:              {dup_path} ({len(key_dups)} Kombinationen)")
    print(f"✅ Accuracy + CI:          {summary_path}")
    print("\n✅ Alle Prüfungen bestanden." if not errors else "\n⚠️ Mit Warnungen geschrieben (STRICT = False).")


if __name__ == "__main__":
    main()