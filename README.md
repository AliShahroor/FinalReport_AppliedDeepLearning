# EviRAG

Final project for Applied Deep Learning at Hamad Bin Khalifa University.

The project studies EviRAG, an evidence-first retrieval-augmented generation system for precision-critical scientific question answering. The report evaluates hybrid retrieval, neural reranking, structured generation, citation validation, abstention, and deterministic answer normalization on the WattBot benchmark and related transfer data.

## Authors

- Ali Shahroor
- Mohammed Al-Ani
- Yin Yang

Ali Shahroor and Mohammed Al-Ani contributed equally.

## Files

- `main.tex`: LaTeX source for the university report.
- `custom.bib`: bibliography.
- `evidencefirst_course_report.pdf`: compiled report.
- `eacl/`: anonymous EACL/CHOMPS submission source and compiled PDF.
- `figures/`: report figures.
- `code/`: scoring, transfer-evaluation, and core EviRAG pipeline scripts.
- `code/README.md`: no-API reproduction instructions and API/Kaggle boundaries.
- `code/reproducibility_check.py`: one-command no-API smoke test.
- `code/evirag_reproducibility_check.ipynb`: executed notebook version of the same check.
- `demo/index.html`: API-free animated, step-by-step presentation demo for the oral presentation.

## Presentation deck

- [EviRAG Slidesgo edited working deck](EviRAG_Slidesgo_Edited_Working_Deck.pptx)
- [Google Slides working copy](https://docs.google.com/presentation/d/1vBOTW1zYI3NryFcEKzxuagAP8AhHBUUpiUZxp-2CdrU/edit)

The deck keeps the original Slidesgo attribution and resource slides. The main
presentation slides were adapted for EviRAG with the project contents,
research question, retrieval and reranking method, ablations, transfer
results, and the EviRAG pipeline figure.

## Compile

The report uses the EACL 2023 style files. With a LaTeX installation:

```bash
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

The public WattBot 2026 result reported in the paper is the blind Kaggle score; local development and transfer experiments are reported separately.

For provenance, the repository also preserves an archived [WattBot 2026 leaderboard snapshot from 5 December 2026](figures/wattbot2026_leaderboard_snapshot_2026-12-05.png). It records the later public competition state and is provided as supplementary evidence, not as a replacement for the recorded `0.966` public score.

The university report is also being prepared as an anonymous submission to the [EACL 2027 Student Research Workshop](https://2027.eacl.org/calls/srw/). This is a preparation statement only; it should be changed to a submission statement after an OpenReview receipt is received.

## Run the code

Clone the repository and run the reproducibility check:

```bash
git clone https://github.com/AliShahroor/FinalReport_AppliedDeepLearning.git
cd FinalReport_AppliedDeepLearning
python3 -m pip install -r code/requirements-minimal.txt
python3 code/reproducibility_check.py
```

The check is deliberately API-free and should print `EviRAG no-API reproducibility check: PASS`. The full retrieval and generation pipeline is available in [`code/pipeline/`](https://github.com/AliShahroor/FinalReport_AppliedDeepLearning/tree/main/code/pipeline); it requires the original WattBot documents, model weights, and GPU resources, which are not redistributed in this report repository.

The same verification is available as an executed [Jupyter notebook](https://github.com/AliShahroor/FinalReport_AppliedDeepLearning/blob/main/code/evirag_reproducibility_check.ipynb).

### QASPER transfer evaluation

The repository also includes the QASPER transfer adapter and the official AllenAI
evaluator. The saved development-set result is Answer F1 `0.458` and Evidence F1
`0.530` in text-evidence-only mode over 1,005 questions. This is a separate
QASPER-format evaluation: SciFact remains retrieval-only, while QASPER uses its
own structured answer format and scorer. The saved outputs are in
[`code/results/`](code/results/), and the evaluator is in
[`code/pipeline/`](code/pipeline/).

To reproduce scoring from saved predictions without an API key:

```bash
python3 code/pipeline/evaluate_qasper_official.py \
  --gold /path/to/qasper-dev-v0.3.json \
  --predictions /path/to/predictions.jsonl \
  --official-evaluator code/pipeline/qasper_official_evaluator.py \
  --output /tmp/qasper_results.json \
  --text-evidence-only
```

## Scope and limitations

The main evaluation is English scientific QA about AI infrastructure and environmental impact. WattBot 2025 is a small 41-question transfer set. SciFact is a retrieval-only diagnostic; QASPER is a full-paper transfer experiment using a QASPER-specific text-only adapter and official scoring, not the WattBot schema. The Kaggle test labels are hidden, so the public score cannot be reproduced locally. Hosted-model calls are optional and require the user's own credentials; the saved no-API outputs and deterministic scorers are the reproducibility path. Results should therefore be read as evidence for this benchmark and transfer setup, not as a universal guarantee across domains, languages, or model families.
