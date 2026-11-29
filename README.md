# ScamBench-KK

**Conversation risk classification in English and Kazakh.** A research project comparing lexical baselines, fine-tuned XLM-R and conditional label diffusion, with a local interface for inspecting predictions.

![Local interface using the expanded TF-IDF CPU baseline](docs/assets/ui-demo.png)

The interface accepts conversation turns and shows the predicted risk, uncalibrated scores, input processing and active model. The screenshot is an illustrative CPU-baseline prediction.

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

- **[Project report](docs/ScamBench_KK_Project_Report.docx)** — problem, data, architecture, experiments, figures, results, errors and improvements.
- **[Technical documentation](docs/ScamBench_KK_Technical_Documentation.docx)** — setup, artifacts, model contracts, commands, local API, reproduction and troubleshooting.
- **[10-minute slides](data/experiments/round2_2026-11-24/submission_10min/ScamBench_KK_10min.pptx)** and [connected speech](data/experiments/round2_2026-11-24/submission_10min/defense_speech.txt).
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

Generated transfer copies, raw corpora, caches and large local weights stay outside Git. Compact experimental evidence, including negative results, is retained. Moved paths are documented in [REPOSITORY_LAYOUT.txt](docs/REPOSITORY_LAYOUT.txt).

## Rebuild and verify

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s scripts -p "test_*.py"
python -m pip install -r requirements/analysis.txt -r requirements/presentation.txt
python scripts/build_project_documents.py
python scripts/prepare_ui_bundle.py
python scripts/build_10min_defense.py
```

Some data-preparation and training commands need external source data or local artifacts; see the reproduction guide. Rebuilding presentation packs also requires the documented generated live-demo bundles. GitHub Actions runs translation integrity checks and CPU inference/regression tests.

Reported GTX 1650 Ti B inference medians are **14.35 ms** English short, **14.29 ms** Kazakh short and **61.99 ms** at 256 tokens. These use two warmups and ten requests per case; setup and UI are excluded. Peak inference allocation is 1,070–1,077 MiB. Training peak memory was not measured; raw timing samples were not supplied.

## Attribution and limitations

Source: [shaw/scambench-training](https://huggingface.co/datasets/shaw/scambench-training), whose dataset card declares **CC BY-SA 4.0**. Pretrained encoder: [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base). Our split construction, translations and review limitations are described in the dataset/model card. No new license for upstream material is implied.

This is a research demonstration. False positives, missed attacks, translation artifacts, label ambiguity and truncation remain documented limitations.
