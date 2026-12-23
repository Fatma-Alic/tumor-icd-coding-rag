#!/usr/bin/env python3
"""Überführt Few-Shot-Prompts in neue Promptformate.

Liest alle JSON-Dateien eines Eingabeordners ein und speichert pro Datei
und Promptformat eine neue JSON-Datei im Ausgabeordner.
"""

import argparse
import json
import re
from functools import partial
from pathlib import Path

# Grundlage: Ausgaben des Qwen-Modells mit Classifier.
# Alle Beispiele bleiben in ihrer Reihenfolge erhalten.


def relative_path(value: str) -> Path:
    """Akzeptiert nur relative Pfade ohne Home-Verzeichnis-Abkürzung."""
    path = Path(value)
    if not value.strip() or path.is_absolute() or value.startswith("~"):
        raise argparse.ArgumentTypeError(
            "Bitte einen relativen Pfad angeben, z. B. data/eingabe."
        )
    return path


def extract_diagnosis(question: str) -> str:
    """Liest die Diagnose aus dem bisherigen Fragetemplate aus."""
    match = re.search(
        r'Tumordiagnose\s+"(.*)"\s*\?\s*$', question, re.DOTALL
    )
    if not match or not match.group(1).strip():
        raise ValueError(f"Diagnose nicht gefunden in: {question!r}")
    return match.group(1)


def validate_block(block: object, number: int) -> list[dict]:
    """Prüft einen Block und gibt seine Fragen zurück."""
    questions = block.get("questions") if isinstance(block, dict) else None
    if not isinstance(questions, list) or len(questions) < 2:
        raise ValueError(
            f"Block {number}: Mindestens ein Beispiel und "
            "eine Zielfrage sind erforderlich."
        )
    for item in questions:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(key), str) for key in ("question", "answer")
        ):
            raise ValueError(
                f"Block {number}: Jeder Eintrag braucht "
                "question und answer als Text."
            )
    return questions


# --- Promptformate ---------------------------------------------------------

def to_zero_shot(
    block: dict,
    questions: list[dict],
    instruction: str,
    conjunction: str,
) -> dict:
    """Zero-Shot: Zielfrage mit allen Beispielcodes als Kandidaten."""
    # Die Bezeichnungen stammen aus den bisherigen Beispiel-Fragen.
    candidates = [
        f"{item['answer']} ({extract_diagnosis(item['question'])})"
        for item in questions[:-1]
    ]
    if len(candidates) == 1:
        candidate_text = candidates[0]
    else:
        candidate_text = ", ".join(candidates[:-1])
        candidate_text += f" {conjunction} {candidates[-1]}"

    # Die Zielantwort wird nicht als Kandidat hinzugefügt.
    target = questions[-1]
    prompt = f"{target['question']} {instruction}: {candidate_text}."
    return {**block, "questions": [{**target, "question": prompt}]}


def to_few_shot(block: dict, questions: list[dict], instruction: str) -> dict:
    """Few-Shot: Anweisung wird an die Zielfrage angehängt."""
    target = questions[-1]
    prompt = f"{target['question']} {instruction}"
    return {
        **block,
        "questions": [*questions[:-1], {**target, "question": prompt}],
    }


def to_system(block: dict, questions: list[dict], system_prompt: str) -> dict:
    """Few-Shot: Anweisung als eigener System-Prompt, Fragen unverändert."""
    return {**block, "system": system_prompt}


PROMPT_FORMATS = {
    # Zero-Shot mit Kandidaten
    "Neutral_Zero_Shot_Prompt_With_Candidates": partial(
        to_zero_shot,
        instruction=(
            "Folgende ICD-10-Codes könnten für deine Entscheidung "
            "hilfreich sein"
        ),
        conjunction="und",
    ),
    "Emphasized_Zero_Shot_Prompt_With_Candidates": partial(
        to_zero_shot,
        instruction=(
            "Berücksichtige bei deiner Entscheidung sorgfältig "
            "die folgenden ICD-10-Codes"
        ),
        conjunction="und",
    ),
    "Constrained_Zero_Shot_Prompt_With_Candidates": partial(
        to_zero_shot,
        instruction="Wähle genau einen der folgenden ICD-10-Codes",
        conjunction="oder",
    ),
    # Few-Shot mit Anweisung in der Zielfrage
    "Neutral_Few_Shot_Prompt": partial(
        to_few_shot,
        instruction=(
            "Die ICD-10-Codes aus den vorherigen Beispielen könnten "
            "für deine Entscheidung hilfreich sein."
        ),
    ),
    "Emphasized_Few_Shot_Prompt": partial(
        to_few_shot,
        instruction=(
            "Berücksichtige bei deiner Entscheidung sorgfältig "
            "die ICD-10-Codes aus den vorherigen Beispielen."
        ),
    ),
    "Constrained_Few_Shot_Prompt": partial(
        to_few_shot,
        instruction=(
            "Wähle genau einen ICD-10-Code aus den vorherigen Beispielen."
        ),
    ),
    # Few-Shot mit System-Prompt
    "Neutral_System_Few_Shot_Prompt": partial(
        to_system,
        system_prompt=(
            "Du bekommst Diagnosen und musst ICD-10-Codes dazu finden. "
            "Die ICD-10-Codes aus den vorherigen Beispielen könnten "
            "für deine Entscheidung hilfreich sein."
        ),
    ),
    "Emphasized_System_Few_Shot_Prompt": partial(
        to_system,
        system_prompt=(
            "Du bekommst Diagnosen und musst ICD-10-Codes dazu finden. "
            "Berücksichtige bei deiner Entscheidung sorgfältig "
            "die ICD-10-Codes aus den vorherigen Beispielen."
        ),
    ),
    "Constrained_System_Few_Shot_Prompt": partial(
        to_system,
        system_prompt=(
            "Du bekommst Diagnosen und musst ICD-10-Codes dazu finden. "
            "Wähle genau einen ICD-10-Code aus den vorherigen Beispielen."
        ),
    ),
}


# --- Ein- und Ausgabe ------------------------------------------------------

def convert_file(input_file: Path) -> dict[str, list[dict]]:
    """Liest eine JSON-Datei und erstellt alle Promptformate."""
    try:
        with input_file.open("r", encoding="utf-8-sig") as file:
            data = json.load(file)
        if not isinstance(data, list):
            raise ValueError("Die JSON-Datei muss eine Liste enthalten.")

        blocks = [
            (block, validate_block(block, number))
            for number, block in enumerate(data, start=1)
        ]
        return {
            name: [converter(block, questions) for block, questions in blocks]
            for name, converter in PROMPT_FORMATS.items()
        }
    except ValueError as error:
        raise ValueError(f"{input_file}: {error}") from error


def main() -> None:
    """Konvertiert alle JSON-Dateien des Eingabeordners."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input_dir", nargs="?", default="prompt_formats", type=relative_path
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="prompt_formats/outputs",
        type=relative_path,
    )
    args = parser.parse_args()

    try:
        if not args.input_dir.is_dir():
            raise ValueError(f"Eingabeordner fehlt: {args.input_dir}")
        if args.input_dir.resolve() == args.output_dir.resolve():
            raise ValueError(
                "Eingabe- und Ausgabeordner müssen verschieden sein."
            )
        input_files = sorted(args.input_dir.glob("*.json"))
        if not input_files:
            raise ValueError(f"Keine JSON-Dateien in: {args.input_dir}")

        # Erst alles konvertieren, damit bei Fehlern nichts halb
        # geschrieben wird.
        outputs = {}
        for input_file in input_files:
            # "Original_Prompt" im Dateinamen durch das Promptformat ersetzen.
            suffix = input_file.stem.removeprefix("Original_Prompt_")
            for name, result in convert_file(input_file).items():
                outputs[args.output_dir / f"{name}_{suffix}.json"] = result

        # Vorhandene Dateien nicht ersetzen.
        existing = [str(path) for path in outputs if path.exists()]
        if existing:
            raise ValueError(
                "Ausgabedateien existieren bereits: " + ", ".join(existing)
            )

        args.output_dir.mkdir(parents=True, exist_ok=True)
        for output_file, result in outputs.items():
            with output_file.open("x", encoding="utf-8") as file:
                json.dump(result, file, ensure_ascii=False, indent=4)
                file.write("\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Fehler: {error}\n")

    print(
        f"{len(input_files)} Dateien in {len(PROMPT_FORMATS)} Formate "
        f"überführt, {len(outputs)} Dateien gespeichert: {args.output_dir}"
    )


if __name__ == "__main__":
    main()