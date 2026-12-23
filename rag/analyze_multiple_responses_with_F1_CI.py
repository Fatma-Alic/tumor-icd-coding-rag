import os
import json
import re
import csv
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import logging
from collections import defaultdict
import csv
import hashlib
from scipy.stats import binomtest

CI_LEVEL = 0.95  # Konfidenzniveau für Clopper-Pearson

logging.basicConfig(
    filename="analyzation.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)


ICD_CODE_PATTERN = re.compile(r"^[A-Z]\d{1,2}(?:\.\d{1,2})?$", re.IGNORECASE)
FIRST_CODE_IN_TEXT_PATTERN = re.compile(
    r"\b(?<![\w/])[A-Z](?![A-Z])\d{1,2}(?:\.\d{1,2})?(?!\.\d|\w|-|/)"
)


def is_code_valid(code: str) -> bool:
    """
    Prüft, ob ein String wie ein ICD(-O/10)-Code aussieht (z. B. "A00", "C50.9").

    Args:
        code (str): Zu prüfender Code-String; kann leer sein. Dient als Kandidat
            für einen ICD-ähnlichen Code.

    Returns:
        bool: True, wenn der String dem ICD-Muster entspricht, sonst False.
    """
    if not code:
        return False
    return bool(ICD_CODE_PATTERN.match(code.strip()))


def norm_code(code: str) -> str:
    """
    Normalisiert einen Code, indem Leerzeichen entfernt und Großbuchstaben erzwungen werden.

    Args:
        code (str): Eingabe-Code, beliebige Groß-/Kleinschreibung und möglicher
            führender/nachgestellter Whitespace.

    Returns:
        str: Getrimmter und in Großbuchstaben konvertierter Code.
    """
    return code.strip().upper()


def get_base_code(code: str) -> str:
    """
    Ermittelt den Basis-Code (alles vor einem Punkt), z. B. aus "C50.9" -> "C50".

    Args:
        code (str): Vollständiger ICD-ähnlicher Code, ggf. mit Subkategorie nach dem Punkt.

    Returns:
        str: Basiscode ohne Nachkomponenten; dient der Partial-Match-Bewertung.
    """
    return norm_code(code).split('.')[0]


def find_first_code(text: str) -> Optional[str]:
    """
    Findet den ersten gültigen ICD-ähnlichen Code in frei formatiertem Text.

    Args:
        text (str): Freitext (z. B. generierte Antwort), in dem ein Code gesucht wird.

    Returns:
        Optional[str]: Der zuerst gefundene Code in Großbuchstaben oder None,
            falls keiner erkannt wurde.
    """
    if not text:
        return None
    m = FIRST_CODE_IN_TEXT_PATTERN.search(text)
    return m.group(0).upper() if m else None


def fmt4(x):
    """
    Formatiert numerische Werte auf vier Nachkommastellen.

    Args:
        x (Any): Beliebiger Wert; falls numerisch (int/float-konvertierbar),
            wird er auf vier Nachkommastellen formatiert. Andernfalls unverändert zurückgegeben.

    Returns:
        Any: Formatierter String bei numerischem Input, sonst Originalwert.
    """
    try:
        return f"{float(x):.4f}"
    except Exception:
        return x


def clopper_pearson(k: int, n: int, conf: float = CI_LEVEL) -> Tuple[float, float]:
    """
    Exaktes Clopper-Pearson-Konfidenzintervall für einen Anteil k/n.

    Args:
        k (int): Anzahl Erfolge (z. B. exakte Treffer).
        n (int): Anzahl Versuche (alle Fragen, inkl. invalid).
        conf (float): Konfidenzniveau, Standard 0.95.

    Returns:
        Tuple[float, float]: (untere Grenze, obere Grenze). Bei n == 0: (0.0, 0.0).
    """
    if n <= 0:
        return 0.0, 0.0
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=conf, method="exact")
    return round(float(ci.low), 4), round(float(ci.high), 4)


def initialize_counter() -> Dict[str, int]:
    """
    Initialisiert den globalen Zähler für Metriken.

    Args:
        (keine)

    Returns:
        Dict[str, int]: Dictionary mit Zählern für:
            - "num questions": Anzahl der Fragen/Items
            - "invalid answer": Anzahl ungültiger Antworten
            - "exact match": Anzahl exakter Übereinstimmungen
            - "partial match code": Anzahl partieller Code-Übereinstimmungen (Basiscode)
            - "false code": Anzahl falscher Codes
            - "false bool": Anzahl falscher Ja/Nein-Antworten
            - "answer length": Gesamtlänge aller Antworten (Zeichen)
    """
    return {
        "num questions": 0,
        "invalid answer": 0,
        "exact match": 0,
        "partial match code": 0,
        "false code": 0,
        "false bool": 0,
        "answer length": 0
    }


def calculate_further_metrics(counter: Dict[str, int]) -> Dict[str, float]:
    """
    Berechnet Accuracy, Partial Accuracy, Invalid/Error Rate und durchschnittliche Antwortlänge
    basierend auf dem gegebenen Counter (inkl. Edge-Case-Behandlung).

    Args:
        counter (Dict[str, int]): Zähler-Dictionary (von initialize_counter),
            enthält Rohzählungen zu Antworten und Kategorien.

    Returns:
        Dict[str, float]: Dictionary mit abgeleiteten Metriken:
            - "accuracy": Anteil exakter Übereinstimmungen bezogen auf gültige Antworten
            - "partial accuracy": Anteil exakter + partieller Übereinstimmungen bezogen auf gültige Antworten
            - "invalid rate": Anteil ungültiger Antworten an allen Fragen
            - "error rate": Anteil ungültiger + falscher Antworten an allen Fragen
            - "average answer length": mittlere Zeichenlänge der Antworten
    """
    num_questions = counter.get("num questions", 0)
    exact_match = counter.get("exact match", 0)
    partial_match = counter.get("partial match code", 0)
    invalid = counter.get("invalid answer", 0)
    false = counter.get("false code", 0) + counter.get("false bool", 0)
    length = counter.get("answer length", 0)

    if num_questions > 0:
        # invalids zählen als falsch => Nenner = num_questions
        accuracy = round(exact_match / num_questions, 4)
        partial_accuracy = round((exact_match + partial_match) / num_questions, 4)

        invalid_rate = round(invalid / num_questions, 4)
        error_rate = round((invalid + false) / num_questions, 4)
        average_answer_length = round(length / num_questions, 4)
    else:
        logging.warning("Keine Fragen im Counter vorhanden. Alle Metriken auf 0.")
        accuracy = partial_accuracy = invalid_rate = error_rate = average_answer_length = 0.0

    # NEU: Clopper-Pearson-KIs (gleicher Nenner wie Accuracy: alle Fragen, invalids = falsch)
    acc_low, acc_high = clopper_pearson(exact_match, num_questions)
    pacc_low, pacc_high = clopper_pearson(exact_match + partial_match, num_questions)
    inv_low, inv_high = clopper_pearson(invalid, num_questions)

    return {
        "accuracy": accuracy,
        "accuracy ci low": acc_low,
        "accuracy ci high": acc_high,
        "partial accuracy": partial_accuracy,
        "partial accuracy ci low": pacc_low,
        "partial accuracy ci high": pacc_high,
        "invalid rate": invalid_rate,
        "invalid rate ci low": inv_low,
        "invalid rate ci high": inv_high,
        "error rate": error_rate,
        "average answer length": average_answer_length,
    }

def check_answer(true_answer: str, generated_answer: str) -> str:
    """
    Kategorisiert eine generierte Antwort in Klassen (Code- oder Ja/Nein-Fragen).

    Args:
        true_answer (str): Erwartete („wahre“) Antwort. Entweder ICD-ähnlicher Code
            oder "Ja"/"Nein".
        generated_answer (str): Vom Modell erzeugte Freitext-Antwort, aus der
            ggf. der erste Code bzw. ein Ja/Nein-Token extrahiert wird.

    Returns:
        str: Eine der Kategorien:
            - "exact match": exakte Übereinstimmung (Code oder Ja/Nein)
            - "partial match code": Basiscode stimmt überein (nur bei Codes)
            - "false code": erkannter Code stimmt nicht
            - "false bool": Ja/Nein stimmt nicht
            - "invalid answer": leer/kein Code/kein Ja/Nein erkennbar
    """
    def find_first_bool(text: str) -> Optional[str]:
        m = re.search(r'\b(ja|nein)\b', (text or "").lower())
        return m.group(0).capitalize() if m else None

    # Leere/ungültige Antwort
    if not generated_answer or not generated_answer.strip():
        logging.warning(f"Leere/ungültige Antwort: '{generated_answer}'")
        return "invalid answer"

    generated_answer = generated_answer.strip()
    # Code-basierte Frage?
    if is_code_valid(true_answer):
        first_code = find_first_code(generated_answer)
        if not first_code:
            return "invalid answer"
        if not is_code_valid(first_code):
            return "invalid answer"

        if norm_code(first_code) == norm_code(true_answer):
            return "exact match"
        if get_base_code(first_code) == get_base_code(true_answer):
            return "partial match code"
        return "false code"

    # Ja/Nein-Fragen
    elif true_answer in ['Ja', 'Nein']:
        first_bool = find_first_bool(generated_answer)
        if not first_bool:
            return "invalid answer"
        if first_bool.lower() == true_answer.lower():
            return "exact match"
        return "false bool"

    return "invalid answer"


def write_csv(output_base_dir: str, dataset_name: str, metrics: List[Dict[str, Any]], epochs: Optional[List[int]] = None) -> None:
    """
    Schreibt epochenweise Metriken in eine CSV-Datei (kompatibel zur bestehenden Pipeline).

    Args:
        output_base_dir (str): Basis-Ausgabeverzeichnis. Darunter wird
            ein Unterordner <dataset_name>/ angelegt.
        dataset_name (str): Name des Datensatzordners. Dient zur Ermittlung
            von Ordner- und Dateinamen.
        metrics (List[Dict[str, Any]]): Liste der Metrik-Dictionaries (eine
            Zeile pro Epoche), inkl. Accuracy/F1 etc.

    Returns:
        None
    """
    dataset_name = os.path.basename(dataset_name)
    dataset_name, _ = os.path.splitext(dataset_name)
    csv_filename = f"analysis_{dataset_name}_with_F1.csv"
    file_path = os.path.join(output_base_dir, dataset_name, csv_filename)

    try:
        with open(file_path, mode='w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([
                "Epoch",
                "Num Questions", "Invalid Answer", "Exact Match", "Partial Match Code",
                "False Code", "False Bool",
                "Accuracy", "Accuracy CI Low", "Accuracy CI High",
                "Partial Accuracy", "Partial Accuracy CI Low", "Partial Accuracy CI High",
                "Invalid Rate", "Invalid Rate CI Low", "Invalid Rate CI High",
                "Error Rate", "Average Answer Length",
                "F1 Exact (macro)", "F1 Exact (weighted)",
                "F1 Partial (macro)", "F1 Partial (weighted)"
            ])
            for i, metric in enumerate(metrics, 0):
                writer.writerow([
                    epochs[i] if epochs is not None else i,
                    metric.get("num questions", 0),
                    metric.get("invalid answer", 0),
                    metric.get("exact match", 0),
                    metric.get("partial match code", 0),
                    metric.get("false code", 0),
                    metric.get("false bool", 0),
                    metric.get("accuracy", 0),
                    metric.get("accuracy ci low", 0),
                    metric.get("accuracy ci high", 0),
                    metric.get("partial accuracy", 0),
                    metric.get("partial accuracy ci low", 0),
                    metric.get("partial accuracy ci high", 0),
                    metric.get("invalid rate", 0),
                    metric.get("invalid rate ci low", 0),
                    metric.get("invalid rate ci high", 0),
                    metric.get("error rate", 0),
                    metric.get("average answer length", 0),
                    metric.get("f1_exact_macro", 0.0),
                    metric.get("f1_exact_weighted", 0.0),
                    metric.get("f1_partial_macro", 0.0),
                    metric.get("f1_partial_weighted", 0.0),
                ])
    except Exception as e:
        logging.error(f"Fehler beim Schreiben der CSV-Datei: {e}")
        print(f"Fehler beim Schreiben der CSV-Datei: {e}")


def save_json(obj: Any, path: str) -> None:
    """
    Speichert ein Python-Objekt als JSON-Datei.

    Args:
        obj (Any): Beliebiges JSON-serialisierbares Objekt (z. B. dict, list).
        path (str): Zielpfad inkl. Dateiname. Fehlende Ordner werden angelegt.

    Returns:
        None
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logging.error(f"Fehler beim Speichern von {path}: {e}")


def save_detailed_results(detailed_results: List[Dict[str, Any]], epoch: int, output_dir: str) -> None:
    """
    Schreibt pro Epoche detaillierte Ergebnisse (Frage/Antwort/Kategorie) als JSON.

    Args:
        detailed_results (List[Dict[str, Any]]): Liste detaillierter Einträge.
        epoch (int): Epochenindex zur Dateibenennung.
        output_dir (str): Zielverzeichnis, in dem die JSON-Datei abgelegt wird.

    Returns:
        None
    """
    output_path = os.path.join(output_dir, f"analysis_epoch_{epoch}.json")
    save_json(detailed_results, output_path)


def compute_f1_per_class(
    items: List[Dict[str, Optional[str]]],
    mode: str = "exact"
) -> Tuple[Dict[str, Dict[str, float]], float, float]:
    """
    Berechnet F1-Kennzahlen pro Klasse sowie Macro-/Weighted-F1 (für exact/partial).

    Args:
        items (List[Dict[str, Optional[str]]]): Liste von Einträgen mit Schlüsseln:
            - "gt_code" (str): Ground-Truth Vollcode.
            - "gt_base" (str): Ground-Truth Basiscode.
            - "pred_code" (Optional[str]): vorhergesagter Vollcode oder None.
            - "pred_base" (Optional[str]): vorhergesagter Basiscode oder None.
        mode (str): "exact" für Vergleich auf Vollcode-Ebene,
            "partial" für Vergleich auf Basiscode-Ebene.

    Returns:
        Tuple[Dict[str, Dict[str, float]], float, float]:
            - per_class_metrics (Dict[str, Dict[str, float]]): je Klasse Metriken inkl.
              "support", "precision", "recall", "f1", sowie Zählwerte "tp", "fp", "tn", "fn".
            - macro_f1 (float): ungewichteter Mittelwert der F1-Werte über Klassen.
            - weighted_f1 (float): nach Support gewichteter Mittelwert der F1-Werte.
    """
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


def analyze_responses(file_path: str) -> Dict[str, Any]:
    """
    Analysiert eine einzelne JSON-Datei mit Modellantworten und erzeugt Metriken.

    Args:
        file_path (str): Pfad zur JSON-Datei mit Einträgen, die Felder wie
            "qa", "true_answer" und "generated_answer" enthalten.

    Returns:
        Dict[str, Any]: Auswertungspaket mit Schlüsseln:
            - "metrics": globale Metriken inkl. Accuracy/F1-Aggregate
            - "detailed_results": Liste mit Frage/GT/Antwort/Kategorie
            - "icd_items": Liste der für F1 nötigen GT/Pred-Paare
            - "per_code_exact": per-Klasse-F1 (Vollcode)
            - "per_code_partial": per-Klasse-F1 (Basiscode)
    """
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except Exception as e:
        logging.error(f"Fehler beim Laden der Datei {file_path}: {e}")
        return {}

    counter = initialize_counter()
    detailed_results: List[Dict[str, Any]] = []
    icd_items: List[Dict[str, Optional[str]]] = []
    item_rows: List[Dict[str, Any]] = []  # NEU: eine Zeile pro Frage (für GLMM)

    for entry in data:
        qa_list = entry.get("qa", [])
        last_qa = qa_list[-1] if qa_list else {}
        question = last_qa.get("question", "")
        true_answer = entry.get("true_answer", "")
        generated_answer = entry.get("generated_answer", "")

        category = check_answer(true_answer, generated_answer)
        counter["num questions"] += 1
        counter[category] += 1
        counter["answer length"] += len(generated_answer or "")

        # NEU: Schlüssel = nur die LETZTE Frage (Tumordiagnose), unabhängig von den
        # Beispielen davor -> identisch über alle Promptarten, LLMs und Epochen
        item_rows.append({
            "case_key": normalize_question(question),
            "ground_truth": true_answer,
            "category": category,
            "correct": int(category == "exact match"),                              # invalid = 0
            "partial_correct": int(category in ("exact match", "partial match code")),  # invalid = 0
            "invalid": int(category == "invalid answer"),
        })

        # Für F1: nur code-basierte GT berücksichtigen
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

        detailed_results.append({
            "question": question,
            "ground_truth": true_answer,
            "generated_answer": generated_answer,
            "category": category
        })

    # Globale (Accuracy etc.)
    metrics = {**counter, **calculate_further_metrics(counter)}

    # F1 Exact & Partial
    per_code_exact, macro_e, weighted_e = compute_f1_per_class(icd_items, mode="exact")
    per_code_part,  macro_p, weighted_p = compute_f1_per_class(icd_items, mode="partial")

    metrics["f1_exact_macro"] = macro_e
    metrics["f1_exact_weighted"] = weighted_e
    metrics["f1_partial_macro"] = macro_p
    metrics["f1_partial_weighted"] = weighted_p

    return {
        "metrics": metrics,
        "detailed_results": detailed_results,
        "icd_items": icd_items,
        "item_rows": item_rows,
        "per_code_exact": per_code_exact,
        "per_code_partial": per_code_part
    }


# =====================================================================
# NEU: GLMM-Tabelle (correct, llm, prompt, case_id)
# =====================================================================

# Tumordiagnose = Text in Anführungszeichen nach "Tumordiagnose", bis zum letzten
# schließenden Anführungszeichen vor dem Fragezeichen. Greedy, damit Anführungszeichen
# INNERHALB der Diagnose nicht stören. Alles davor/danach (Anweisungen, Zusätze wie
# "Wähle genau einen ICD-10-Code ...") wird ignoriert.
DIAGNOSIS_PATTERN = re.compile(r'Tumordiagnose\s*["„“]([\s\S]*)["“”]\s*\?')
# Fallback, falls ein Prompt das Wort "Tumordiagnose" nicht enthält
DIAGNOSIS_FALLBACK_PATTERN = re.compile(r'["„“]([\s\S]*)["“”]\s*\?')

_diagnosis_fallback_count = 0


def normalize_question(question: str) -> str:
    """
    Extrahiert NUR die Tumordiagnose aus der letzten Frage, z. B.
      'Antworte nur mit dem ICD-10-Code. Was ist der ICD-10-Code für die Tumordiagnose
       "NSCLC ... Stadium: IVa"? Wähle genau einen ICD-10-Code aus den vorherigen Beispielen.'
      -> 'NSCLC ... Stadium: IVa'
    Damit ist der Schlüssel unabhängig von Anweisungen und Promptstruktur.
    """
    global _diagnosis_fallback_count
    q = (question or "").strip()
    m = DIAGNOSIS_PATTERN.search(q) or DIAGNOSIS_FALLBACK_PATTERN.search(q)
    if m:
        diagnosis = m.group(1)
    else:
        _diagnosis_fallback_count += 1
        logging.warning(f"Keine Tumordiagnose in Anführungszeichen gefunden, nutze ganze Frage: {q[:200]}")
        diagnosis = q
    return " ".join(diagnosis.split())


def _find_response_files(dataset_path: str) -> List[Tuple[int, str]]:
    """Liefert [(epoch, pfad)] für einen Promptart-Ordner (gleiche Logik wie in der Analyse)."""
    files = [f for f in os.listdir(dataset_path) if f.endswith(".json")]
    epoch_files = [f for f in files if re.fullmatch(r"responses_epoch_\d+\.json", f)]
    if epoch_files:
        return sorted((int(re.search(r"epoch_(\d+)", f).group(1)), os.path.join(dataset_path, f))
                      for f in epoch_files)
    prio = []
    for f in files:
        p = os.path.join(dataset_path, f)
        if f == "responses.json":
            prio.append((0, p))
        elif f.startswith("responses_"):
            prio.append((1, p))
    if not prio:
        return []
    prio.sort(key=lambda x: x[0])
    return [(0, prio[0][1])]


def build_glmm_table(responses_root: str, output_dir: str,
                     case_id_map_path: Optional[str] = None,
                     expected_cases: Optional[int] = 2024,
                     prompt_filter: Optional[str] = None,
                     output_name: str = "glmm_data.csv") -> Optional[str]:
    """
    Baut EINE Long-Format-Tabelle über alle LLMs und Promptarten:

        correct, llm, prompt, case_id, partial_correct, invalid, epoch

    Erwartete Ordnerstruktur:
        <responses_root>/<llm>/<promptart>/responses_epoch_*.json  (oder responses*.json)

    Die case_id (1..N) wird NUR aus der letzten Frage (Tumordiagnose) gebildet.
    Damit hat jede Diagnose über alle Promptarten, LLMs und Epochen dieselbe Nummer,
    egal welche Beispiele davor im Prompt standen.

    Die Zuordnung case_id <-> Diagnose wird in case_ids.csv gespeichert und bei
    späteren Läufen wiederverwendet (case_id_map_path), damit die Nummern stabil bleiben.

    prompt_filter: nur Promptart-Ordner, deren Name diesen Text enthält (z. B. "ICD10"
        oder "ICDO"). ICD-10 und ICD-O getrennt auswerten, da die Ground Truth verschieden ist.

    Returns:
        Pfad der GLMM-CSV oder None.
    """
    os.makedirs(output_dir, exist_ok=True)
    case_id_map_path = case_id_map_path or os.path.join(
        output_dir, f"case_ids_{os.path.splitext(output_name)[0]}.csv")

    global _diagnosis_fallback_count
    _diagnosis_fallback_count = 0

    # 1) Alle Antworten einsammeln
    raw_rows: List[Dict[str, Any]] = []
    for llm in sorted(os.listdir(responses_root)):
        llm_path = os.path.join(responses_root, llm)
        if not os.path.isdir(llm_path):
            continue
        for prompt in sorted(os.listdir(llm_path)):
            prompt_path = os.path.join(llm_path, prompt)
            if not os.path.isdir(prompt_path):
                continue
            if prompt_filter and prompt_filter not in prompt:
                continue
            for epoch, file_path in _find_response_files(prompt_path):
                result = analyze_responses(file_path)
                for row in result.get("item_rows", []):
                    raw_rows.append({"llm": llm, "prompt": prompt, "epoch": epoch, **row})

    if not raw_rows:
        print("Keine Antwortdateien gefunden.")
        return None

    if _diagnosis_fallback_count:
        msg = (f"⚠️ Bei {_diagnosis_fallback_count} Frage(n) wurde keine Tumordiagnose in "
               f"Anführungszeichen gefunden (Details im Log).")
        print(msg); logging.warning(msg)

    # 2) case_id-Zuordnung laden oder neu erstellen
    key_to_id: Dict[str, int] = {}
    key_to_gt: Dict[str, str] = {}
    if os.path.exists(case_id_map_path):
        with open(case_id_map_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key_to_id[r["diagnosis"]] = int(r["case_id"])
                key_to_gt[r["diagnosis"]] = r["ground_truth"]
        print(f"case_id-Zuordnung geladen: {case_id_map_path} ({len(key_to_id)} Diagnosen)")

    new_keys = sorted({r["case_key"] for r in raw_rows} - set(key_to_id))
    if new_keys and key_to_id:
        msg = (f"⚠️ {len(new_keys)} Diagnose(n) sind nicht in {case_id_map_path} enthalten "
               f"und bekommen neue IDs. Prüfe, ob sich die letzte Frage zwischen Promptarten unterscheidet.")
        print(msg); logging.warning(msg)
    next_id = max(key_to_id.values(), default=0) + 1
    for k in new_keys:
        key_to_id[k] = next_id
        next_id += 1

    # Ground Truth je Diagnose prüfen (muss überall gleich sein)
    conflicts = set()
    for r in raw_rows:
        gt = norm_code(r["ground_truth"]) if r["ground_truth"] else ""
        prev = key_to_gt.setdefault(r["case_key"], gt)
        if prev != gt:
            conflicts.add(r["case_key"])
    if conflicts:
        msg = f"⚠️ {len(conflicts)} Diagnose(n) haben unterschiedliche Ground Truths in verschiedenen Dateien."
        print(msg); logging.warning(msg)

    # Zuordnung speichern (Diagnosetext steht NUR hier, nicht in der GLMM-Tabelle)
    with open(case_id_map_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "ground_truth", "diagnosis"])
        for k, cid in sorted(key_to_id.items(), key=lambda x: x[1]):
            w.writerow([cid, key_to_gt.get(k, ""), k])

    # 3) Konsistenzprüfung je LLM x Promptart x Epoche
    groups: Dict[Tuple[str, str, int], List[int]] = defaultdict(list)
    for r in raw_rows:
        groups[(r["llm"], r["prompt"], r["epoch"])].append(key_to_id[r["case_key"]])
    print(f"\nEindeutige Diagnosen insgesamt: {len(key_to_id)}"
          + (f" (erwartet: {expected_cases})" if expected_cases else ""))
    if expected_cases and len(key_to_id) != expected_cases:
        print("⚠️ Anzahl eindeutiger Diagnosen weicht ab! Wahrscheinlich unterscheidet sich der Text "
              "der letzten Frage zwischen Promptarten (z. B. Kandidaten-Codes in der Frage).")
    for (llm, prompt, epoch), ids in sorted(groups.items()):
        n, n_unique = len(ids), len(set(ids))
        flag = ""
        if n != n_unique:
            flag += f"  ⚠️ {n - n_unique} doppelte case_ids"
        if expected_cases and n_unique != expected_cases:
            flag += f"  ⚠️ {n_unique} statt {expected_cases} Diagnosen"
        print(f"  {llm} | {prompt} | Epoche {epoch}: {n} Zeilen, {n_unique} case_ids{flag}")

    # 4) GLMM-Tabelle schreiben
    out_csv = os.path.join(output_dir, output_name)
    fieldnames = ["correct", "llm", "prompt", "case_id", "partial_correct", "invalid", "epoch"]
    rows_out = sorted(
        ({"correct": r["correct"], "llm": r["llm"], "prompt": r["prompt"],
          "case_id": key_to_id[r["case_key"]], "partial_correct": r["partial_correct"],
          "invalid": r["invalid"], "epoch": r["epoch"]} for r in raw_rows),
        key=lambda r: (r["llm"], r["prompt"], r["epoch"], r["case_id"])
    )
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)
    print(f"\nGLMM-Tabelle geschrieben: {out_csv} ({len(rows_out)} Zeilen)")
    print(f"case_id-Zuordnung: {case_id_map_path}")
    logging.info(f"GLMM-Tabelle geschrieben: {out_csv}")
    return out_csv


def analyze_multiple_responses_on_model(responses_directory: str, output_directory: str) -> None:
    """
    Analysiert alle Datensatzordner in einem Modell-Ordner und schreibt CSV-Ergebnisse.

    Args:
        responses_directory (str): Wurzelverzeichnis, das Unterordner pro Datensatz enthält.
            Jeder Datensatzordner enthält entweder mehrere Epochendateien
            (responses_epoch_*.json) oder eine einzelne JSON (z. B. responses.json).
        output_directory (str): Ausgabeverzeichnis, in dem pro Modell und Datensatz
            CSV-Dateien erzeugt werden.

    Returns:
        None
    """


    def _write_single_final_row_csv(dataset_output_path: str, dataset_name: str, metrics: Dict[str, Any], source_file: str) -> str:
        """
        Schreibt genau eine Metrikzeile in eine CSV (final_results_<dataset>_with_F1.csv).

        Args:
            dataset_output_path (str): Zielordner für die CSV.
            dataset_name (str): Datensatzname zur Dateibenennung.
            metrics (Dict[str, Any]): Metriken (z. B. Accuracy/F1) für die Zeile.
            source_file (str): Quelldateiname, der in der ersten Spalte dokumentiert wird.

        Returns:
            str: Vollständiger Pfad der erzeugten CSV-Datei.
        """
        out_csv = os.path.join(dataset_output_path, f"final_results_{dataset_name}_with_F1.csv")
        headers = [
            "File",
            "Num Questions", "Invalid Answer", "Exact Match", "Partial Match Code", "False Code", "False Bool",
            "Accuracy", "Accuracy CI Low", "Accuracy CI High",
            "Partial Accuracy", "Partial Accuracy CI Low", "Partial Accuracy CI High",
            "Invalid Rate", "Invalid Rate CI Low", "Invalid Rate CI High",
            "Error Rate", "Average Answer Length",
            "F1 Exact (macro)", "F1 Exact (weighted)",
            "F1 Partial (macro)", "F1 Partial (weighted)"
        ]
        row = [
            os.path.basename(source_file),
            fmt4(metrics.get("num questions", 0)),
            fmt4(metrics.get("invalid answer", 0)),
            fmt4(metrics.get("exact match", 0)),
            fmt4(metrics.get("partial match code", 0)),
            fmt4(metrics.get("false code", 0)),
            fmt4(metrics.get("false bool", 0)),
            fmt4(metrics.get("accuracy", 0.0)),
            fmt4(metrics.get("accuracy ci low", 0.0)),
            fmt4(metrics.get("accuracy ci high", 0.0)),
            fmt4(metrics.get("partial accuracy", 0.0)),
            fmt4(metrics.get("partial accuracy ci low", 0.0)),
            fmt4(metrics.get("partial accuracy ci high", 0.0)),
            fmt4(metrics.get("invalid rate", 0.0)),
            fmt4(metrics.get("invalid rate ci low", 0.0)),
            fmt4(metrics.get("invalid rate ci high", 0.0)),
            fmt4(metrics.get("error rate", 0.0)),
            fmt4(metrics.get("average answer length", 0.0)),
            fmt4(metrics.get("f1_exact_macro", 0.0)),
            fmt4(metrics.get("f1_exact_weighted", 0.0)),
            fmt4(metrics.get("f1_partial_macro", 0.0)),
            fmt4(metrics.get("f1_partial_weighted", 0.0)),
        ]
        os.makedirs(dataset_output_path, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)  # Komma-Delimiter (wie write_csv)
            writer.writerow(headers)
            writer.writerow(row)
        return out_csv

    os.makedirs(output_directory, exist_ok=True)

    model_name = os.path.basename(os.path.normpath(responses_directory))
    model_output_path = os.path.join(output_directory, model_name)
    os.makedirs(model_output_path, exist_ok=True)

    dataset_names = [
        name for name in os.listdir(responses_directory)
        if os.path.isdir(os.path.join(responses_directory, name))
    ]

    for dataset_name in dataset_names:
        logging.info(f"Starte Analyse für Modell: {model_name} | Datensatz: {dataset_name}")
        dataset_path = os.path.join(responses_directory, dataset_name)
        dataset_output_path = os.path.join(model_output_path, dataset_name)
        os.makedirs(dataset_output_path, exist_ok=True)

        metrics_list: List[Dict[str, Any]] = []

        # === Epochen-Dateien vorhanden? ===
        epoch_files = [f for f in os.listdir(dataset_path)
                       if f.startswith("responses_epoch_") and f.endswith(".json")]
        epochs = sorted(set(int(re.search(r"epoch_(\d+)", f).group(1)) for f in epoch_files))

        if epochs:
            # Mehrere Epochen: nur CSV-Ausgabe (keine JSON-Dateien)
            analyzed_epochs: List[int] = []
            for epoch in epochs:
                file_name = f"responses_epoch_{epoch}.json"
                file_path = os.path.join(dataset_path, file_name)
                if not os.path.exists(file_path):
                    logging.warning(f"Datei nicht gefunden: {file_path}")
                    continue

                analysis_result = analyze_responses(file_path)
                if not analysis_result:
                    continue
                metrics_list.append(analysis_result["metrics"])
                analyzed_epochs.append(epoch)

            # Mehrzeilige CSV wie gehabt (jetzt mit echten Epochennummern + KIs)
            write_csv(model_output_path, dataset_name, metrics_list, epochs=analyzed_epochs)

            logging.info(f"Analyse für Datensatz {dataset_name} (mit Epochen) abgeschlossen: analysis_{dataset_name}.csv")

        else:
            # Single-JSON-Modus (Base-Model): nur eine finale CSV-Zeile, keine JSON-Dateien
            candidates = []
            prio = []
            for f in os.listdir(dataset_path):
                p = os.path.join(dataset_path, f)
                if os.path.isfile(p) and f.lower().endswith(".json"):
                    candidates.append(p)
                    if f == "responses.json":
                        prio.append((0, p))
                    elif f.startswith("responses_"):
                        prio.append((1, p))
                    else:
                        prio.append((2, p))

            if not candidates:
                logging.warning(f"Keine JSON-Datei im Datensatzordner gefunden: {dataset_path}")
                continue

            prio.sort(key=lambda x: x[0])
            json_path = prio[0][1]  # bevorzugte Datei

            analysis_result = analyze_responses(json_path)

            # Eine einzige CSV-Zeile mit allen Endmetriken
            out_csv = _write_single_final_row_csv(
                dataset_output_path=dataset_output_path,
                dataset_name=dataset_name,
                metrics=analysis_result["metrics"],
                source_file=json_path
            )
            logging.info(f"Finale Ein-Zeilen-CSV geschrieben: {out_csv}")
            logging.info(f"Analyse für Datensatz {dataset_name} (Single-JSON) abgeschlossen.")


def format_value(x):
    """
    Formatiert numerische Werte als Prozent-String mit zwei Nachkommastellen.

    Args:
        x (Any): Wert, der als Prozentzahl formatiert werden soll (i. d. R. float).
            Nicht-numerische Werte werden in einen String konvertiert.

    Returns:
        str: Prozentdarstellung (z. B. "12.34%") oder String-Repräsentation bei
            nicht-numerischem Input. Exakt 0 wird als "0.00%" ausgegeben.
    """
    if isinstance(x, (int, float)):
        percent_value = x * 100
        if percent_value == 0:
            return "0.00%"
        else:
            return f"{percent_value:.2f}%"
    else:
        return str(x)