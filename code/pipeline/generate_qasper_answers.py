#!/usr/bin/env python3
"""Generate QASPER answers from retrieved paragraph evidence with vLLM."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

SYSTEM = """You answer questions about scientific papers using only the supplied evidence.
Return exactly one JSON object with fields: answer, answer_type, evidence_ids.
answer_type must be one of: extractive, free_form, yes_no, unanswerable.
For yes_no, answer must be exactly yes or no. For unanswerable, answer must be unanswerable.
evidence_ids must contain only paragraph IDs from the supplied evidence, such as p12.
Use the smallest set of evidence paragraphs that supports the answer. Output JSON only."""


def prompt(record):
    evidence = "\n\n".join(
        f"[{x['doc_id']}] {x['text']}" for x in record["candidates"]
    )
    return f"{SYSTEM}\n\nPaper: {record['title']}\nQuestion: {record['question']}\n\nEvidence:\n{evidence}\n\nJSON:"


def parse(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-output-tokens", type=int, default=512)
    args = ap.parse_args()
    records = [json.loads(x) for x in args.retrieval.read_text(encoding="utf-8").splitlines() if x.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(model=args.model, trust_remote_code=True, max_model_len=args.max_model_len, gpu_memory_utilization=0.92, max_num_seqs=args.batch_size)
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_output_tokens, seed=34060)
    with args.output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(records), args.batch_size):
            batch = records[start:start + args.batch_size]
            prompts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt(r)}], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
            outputs = llm.generate(prompts, sampling)
            for record, output in zip(batch, outputs):
                raw = output.outputs[0].text
                handle.write(json.dumps({"id": record["id"], "raw": raw, "parsed": parse(raw)}, ensure_ascii=False) + "\n")
            print(f"generated {min(start + len(batch), len(records))}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
