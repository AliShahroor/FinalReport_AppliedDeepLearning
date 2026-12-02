#!/usr/bin/env python3
"""Prepare QASPER development questions and BM25 paragraph evidence."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from rank_bm25 import BM25Okapi

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens(text):
    return TOKEN_RE.findall(str(text).lower())


def answer_kind(answer):
    if answer.get("unanswerable"):
        return "unanswerable"
    if answer.get("extractive_spans"):
        return "extractive"
    if answer.get("yes_no") is not None:
        return "yes_no"
    return "free_form"


def evidence_ids(answer, paragraphs):
    ids = []
    for evidence in answer.get("evidence", []):
        ev = set(tokens(evidence))
        if not ev:
            continue
        scores = [len(ev & set(tokens(p["text"]))) for p in paragraphs]
        best = max(scores, default=0)
        if best:
            ids.extend(f"p{i}" for i, score in enumerate(scores) if score == best)
    return sorted(set(ids))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=12)
    args = ap.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    questions = []
    labels = {}
    retrieval = []

    for paper_id, paper in data.items():
        paragraphs = []
        for section in paper.get("full_text", []):
            section_name = section.get("section_name", "")
            for paragraph in section.get("paragraphs", []):
                paragraphs.append({"id": f"p{len(paragraphs)}", "text": f"{section_name} {paragraph}"})
        if not paragraphs:
            continue
        bm25 = BM25Okapi([tokens(p["text"]) for p in paragraphs])
        for qa in paper.get("qas", []):
            qid = f"{paper_id}::{qa['question_id']}"
            annotations = []
            for annotation in qa.get("answers", []):
                answer = annotation.get("answer", {})
                annotations.append({
                    "kind": answer_kind(answer),
                    "extractive_spans": answer.get("extractive_spans", []),
                    "yes_no": answer.get("yes_no"),
                    "free_form_answer": answer.get("free_form_answer", ""),
                    "unanswerable": bool(answer.get("unanswerable")),
                    "evidence_ids": evidence_ids(answer, paragraphs),
                })
            questions.append({"id": qid, "paper_id": paper_id, "title": paper.get("title", ""), "question": qa["question"]})
            labels[qid] = {"paper_id": paper_id, "question": qa["question"], "answers": annotations}
            scores = bm25.get_scores(tokens(qa["question"]))
            order = list(scores.argsort()[::-1][: args.top_k])
            retrieval.append({
                "id": qid,
                "paper_id": paper_id,
                "title": paper.get("title", ""),
                "question": qa["question"],
                "candidates": [
                    {"doc_id": paragraphs[i]["id"], "title": paper.get("title", ""), "page": "", "text": paragraphs[i]["text"]}
                    for i in order
                ],
            })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(questions).to_csv(args.out_dir / "questions.csv", index=False)
    (args.out_dir / "retrieval.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in retrieval) + "\n", encoding="utf-8")
    (args.out_dir / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print(f"prepared {len(questions)} questions from {len(data)} papers")


if __name__ == "__main__":
    main()
