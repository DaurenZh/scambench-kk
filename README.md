# ScamBench-KK

**Conversation risk classification in English and Kazakh.** A research project comparing lexical baselines, fine-tuned XLM-R and conditional label diffusion, with a local interface for inspecting predictions.

![Local interface using the expanded TF-IDF CPU baseline](docs/assets/ui-demo.png)

The interface accepts conversation turns and shows the predicted risk, uncalibrated scores, input processing and active model. The screenshot is an illustrative CPU-baseline prediction.

The [Round 3 summary](reports/ROUND3_RESULTS_SUMMARY.txt) records completed data controls, precision checks, three-seed replication and context experiments. Base averages **0.9196 ± 0.0031** development macro-F1 versus **0.9165 ± 0.0015** with English additions (sample SD, seeds 42/0/1). At seed 42, contents-only 256 scored **0.9168**, speaker tags 256 **0.9137**, and contents-only 512 **0.8971**, using matching BF16.

The [inference-only crossover](data/experiments/round3_2026-11-30/context_crossover_verified/RESULT_REVIEW.txt) reproduced all native references. Each saved model had higher three-class F1 at its original input cap; 256-trained → 256-evaluated remained highest. Contents-only 256 remains the Round 3 reference. Further training, independent label/translation review and fresh evaluation are deferred. These development findings do not replace the historical test results below.

The current defense includes the complete project and Round 3: **[presentation](docs/defense/ScamBench_KK_Defense_2026-12-06.pptx)**, **[connected 10-minute speech](reports/defense_2026-12-06/speech.txt)** and [defense Q&A](reports/defense_2026-12-06/Q_AND_A.txt).

## Run the local demo

Python 3.11 is recommended for the pinned CPU environment. From the repository root:

```sh
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements/live-cpu.txt
python demo/server.py --open
```

This loads the included **expanded word TF-IDF baseline**. It needs no training data, GPU or model download. Open `http://127.0.0.1:8765` if the browser does not open automatically. Stop with Ctrl+C.

To run **XLM-R B**, use your existing CUDA environment and complete saved B model folder:

```sh
python demo/server.py --backend xlmr --model "<complete B model folder>" --device cuda --open
```

The folder must include weights, tokenizer files, `run.json` and `training_summary.json`. Large XLM-R weights are external to this repository. The selected backend stays visible on screen.

To copy the existing Windows Model B to your Mac for CPU inference, use the [verified transfer instructions](reports/MODEL_B_ON_MAC.txt). The exporter transfers inference files without optimizer/checkpoint copies; the importer checks the recorded B weight fingerprint.

The CLI and existing notebooks remain available:

```sh
python scripts/live_risk_demo.py predict --interactive
python scripts/live_risk_demo.py predict --backend xlmr --model "<complete B model folder>" --device cuda --interactive
```

Use `:reset` for an independent CLI conversation and `:quit` to exit. Build a Windows transfer ZIP with `python scripts/prepare_ui_bundle.py`; its `START_HERE.txt` contains setup instructions.

## Results and interpretation

Fixed historical reference test: 300 English and 300 aligned Kazakh conversations, with 100 examples per risk class in each language.

| Model | EN risk macro-F1 | KK risk macro-F1 | KK binary macro-F1 |
|---|---:|---:|---:|
| Clean word TF-IDF | 0.6900 | 0.6675 | 0.8983 |
| Clean XLM-R A | — | 0.6367 | 0.9117 |
| Expanded word TF-IDF | 0.6947 | 0.7051 | **0.9121** |
| Expanded XLM-R B | **0.7690** | **0.7175** | 0.9052 |

B improves Kazakh macro-F1 over A by 0.0807, but its lead over matched expanded TF-IDF is uncertain: paired 95% interval **[−0.0489, +0.0769]**. B recognizes only **43/100 SCAM examples as SCAM**; many become SUSPICIOUS. Higher three-class F1 did not improve every binary detection measure.

These are exploratory results on a repeatedly consulted historical test. Independent confirmation, native-speaker translation review and source-label review remain pending. The 27 authored conversation cases are qualitative diagnostics, not another accuracy benchmark. Conditional label diffusion did not establish an advantage over matched MLP heads in the tested configurations.

## How it works

```mermaid
flowchart LR
    A[Conversation turns] --> B[Join message contents]
    B --> C[Word TF-IDF + linear SVM]
    B --> D[XLM-R subwords: head + tail, max 256]
    D --> E[12-layer encoder + classification head]
    C --> F[LEGITIMATE / SUSPICIOUS / SCAM]
    E --> F
    F --> G[Scores, timing and input inspection]
```

XLM-R B fine-tunes all 278 million parameters. Training uses 11,824 English and 4,230 machine-translated Kazakh examples, batch 1 with accumulation 32, Adafactor and development-based early stopping. Checkpoint 2508 near epoch five was restored after stopping near epoch seven.

The UI reuses the existing inference code. It runs on loopback, holds the conversation in the browser, and performs no moderation actions. Scores are uncalibrated. Browser checks passed with the portable CPU model; the CUDA UI requires rehearsal on the Windows machine.

## Report, documentation and defense

- **[Refined presentation](docs/defense/ScamBench_KK_Defense_2026-12-06.pptx)** and **[connected speech](reports/defense_2026-12-06/speech.txt)** — 13 main slides, a 10-minute rehearsal plan and six technical backups.
- **[Round 3 supplement](reports/ROUND3_RESULTS_SUMMARY.txt)** — controlled data, seed, context and inference findings through 6 December.
- **[Project report](docs/ScamBench_KK_Project_Report.docx)** and **[technical documentation](docs/ScamBench_KK_Technical_Documentation.docx)** — the detailed baseline/Model B report and implementation reference from 29 November. Read the Round 3 supplement for subsequent experiments.
- [Defense Q&A](reports/defense_2026-12-06/Q_AND_A.txt), [slide script](reports/defense_2026-12-06/slide_script.json) and [previous deck](docs/archive/ScamBench_KK_10min_pre_round3.pptx).
- [Reproduction guide](reports/REPRODUCIBILITY.txt), [dataset/model card](reports/DATASET_MODEL_CARD.txt), [model study guide](reports/MODEL_STUDY_GUIDE.txt), [defense runbook](reports/DEFENSE_RUNBOOK.txt).
- [Documentation map](docs/INDEX.txt), [script map](scripts/INDEX.txt), [historical engineering journal](docs/archive/EXPLANATION.md).

## Repository map

| Path | Contents |
|---|---|
| `demo/` | Local browser server, frontend and frozen authored cases |
| `models/tfidf_expanded/` | Portable JSON/NPZ baseline, checksums and model card |
| `scripts/` | Canonical data, training, evaluation, packaging and report builders |
| `notebooks/` | Experiment notebooks; preserved executed Windows demo in `archive/` |
| `docs/`, `reports/` | Current documents, usage guides, figures and historical notes |
| `data/imports/` | Preserved returned Windows results for A, B and diagnostics |
| `data/experiments/` | Verified metrics, comparisons, plots and defense materials |
| `requirements/` | CPU, analysis, presentation and recorded Windows versions |

Generated transfer copies, raw corpora, detailed Windows exports, caches and large local weights stay outside Git. Compact verification receipts, summaries, hashes and negative results are retained. Moved paths are documented in [REPOSITORY_LAYOUT.txt](docs/REPOSITORY_LAYOUT.txt).

## Rebuild and verify

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s scripts -p "test_*.py"
python -m pip install -r requirements/analysis.txt -r requirements/presentation.txt
python scripts/build_project_documents.py
python scripts/prepare_ui_bundle.py
```

Some data-preparation and training commands need external source data or local artifacts; see the reproduction guide. The refined deck's editable source is [build_refined_defense.mjs](scripts/build_refined_defense.mjs), with build instructions in [docs/defense](docs/defense/README.txt). Historical presentation builders retain their original data requirements. GitHub Actions runs translation integrity checks and CPU inference/regression tests.

Reported GTX 1650 Ti B inference medians are **14.35 ms** English short, **14.29 ms** Kazakh short and **61.99 ms** at 256 tokens. These use two warmups and ten requests per case; setup and UI are excluded. Peak inference allocation is 1,070–1,077 MiB. Training peak memory was not measured; raw timing samples were not supplied.

## Attribution and limitations

Source: [shaw/scambench-training](https://huggingface.co/datasets/shaw/scambench-training), whose dataset card declares **CC BY-SA 4.0**. Pretrained encoder: [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base). Our split construction, translations and review limitations are described in the dataset/model card. No new license for upstream material is implied.

This is a research demonstration. False positives, missed attacks, translation artifacts, label ambiguity and truncation remain documented limitations.
