#!/usr/bin/env python3
"""Adapt EviRAG QASPER outputs to AllenAI's official evaluator."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_official(path: Path):
    spec = importlib.util.spec_from_file_location("qasper_official_evaluator", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load evaluator: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paragraph_texts(paper: dict) -> dict[str, str]:
    texts = {}
    index = 0
    for section in paper.get("full_text", []):
        for paragraph in section.get("paragraphs", []):
            texts[f"p{index}"] = paragraph
            index += 1
    return texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--official-evaluator", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--text-evidence-only", action="store_true")
    args = ap.parse_args()

    data = json.loads(args.gold.read_text(encoding="utf-8"))
    qid_to_paragraphs = {
        f"{paper_id}::{qa['question_id']}": paragraph_texts(paper)
        for paper_id, paper in data.items()
        for qa in paper.get("qas", [])
    }
    predicted = {}
    for line in args.predictions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        parsed = item.get("parsed") or {}
        qid = str(item["id"])
        evidence = qid_to_paragraphs.get(qid, {})
        predicted[qid.split("::", 1)[-1]] = {
            "answer": str(parsed.get("answer", "Unanswerable")),
            "evidence": [evidence[e] for e in parsed.get("evidence_ids", []) if e in evidence],
        }

    evaluator = load_official(args.official_evaluator)
    gold = evaluator.get_answers_and_evidence(data, args.text_evidence_only)
    result = evaluator.evaluate(gold, predicted)
    result["prediction_records"] = len(predicted)
    result["evidence_mapping"] = "paragraph IDs mapped to original QASPER paragraph text"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
