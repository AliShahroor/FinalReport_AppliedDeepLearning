#!/usr/bin/env python3
"""Evaluate QASPER answer and evidence F1 from adapter outputs."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


TOKEN_RE = re.compile(r"[a-z0-9]+")


def toks(text):
    return TOKEN_RE.findall(str(text).lower())


def f1(pred, gold):
    p, g = toks(pred), toks(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    overlap = Counter(p) & Counter(g)
    common = sum(overlap.values())
    return 2 * common / (len(p) + len(g)) if common else 0.0


def answer_text(annotation):
    if annotation["unanswerable"]:
        return "unanswerable"
    if annotation["yes_no"] is not None:
        return "yes" if annotation["yes_no"] else "no"
    if annotation["extractive_spans"]:
        return " ".join(annotation["extractive_spans"])
    return annotation["free_form_answer"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    predictions = {json.loads(line)["id"]: json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()}
    rows = []
    for qid, label in labels.items():
        pred = predictions.get(qid, {}).get("parsed") or {"answer": "unanswerable", "answer_type": "unanswerable", "evidence_ids": []}
        refs = label["answers"]
        answer_f1 = max(f1(pred.get("answer", ""), answer_text(ref)) for ref in refs) if refs else 0.0
        evidence_f1s = []
        pred_e = set(pred.get("evidence_ids", []))
        for ref in refs:
            gold_e = set(ref["evidence_ids"])
            common = len(pred_e & gold_e)
            evidence_f1s.append(2 * common / (len(pred_e) + len(gold_e)) if pred_e or gold_e else 1.0)
        rows.append({"id": qid, "answer_f1": answer_f1, "evidence_f1": max(evidence_f1s or [0.0]), "kind": refs[0]["kind"] if refs else "unknown"})
    result = {"n": len(rows), "answer_f1": sum(r["answer_f1"] for r in rows) / len(rows), "evidence_f1": sum(r["evidence_f1"] for r in rows) / len(rows), "by_type": {}}
    for kind in sorted({r["kind"] for r in rows}):
        subset = [r for r in rows if r["kind"] == kind]
        result["by_type"][kind] = {"n": len(subset), "answer_f1": sum(r["answer_f1"] for r in subset) / len(subset), "evidence_f1": sum(r["evidence_f1"] for r in subset) / len(subset)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
