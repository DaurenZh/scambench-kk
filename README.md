# ScamBench-KK — current defense and reproducibility

**Latest model:** expanded-data XLM-R B. Kazakh test macro-F1 **0.7175**;
matched expanded word TF-IDF **0.7051**. The Kazakh difference against that
baseline remains uncertain. A/B results use the historical reference test;
independent confirmation and translation/label review are pending.

- **10-minute defense:** [slides](data/experiments/round2_2026-11-24/submission_10min/ScamBench_KK_10min.pptx), [speech](data/experiments/round2_2026-11-24/submission_10min/defense_speech.txt), and [runbook](reports/DEFENSE_RUNBOOK.txt)
- **Technical setup, data preparation, train/evaluate and checkpoint loading:**
  [reports/REPRODUCIBILITY.txt](reports/REPRODUCIBILITY.txt)
- **Dataset/model card, usage, ethics and limitations:**
  [reports/DATASET_MODEL_CARD.txt](reports/DATASET_MODEL_CARD.txt)
- **Detailed model study guide:** [reports/MODEL_STUDY_GUIDE.txt](reports/MODEL_STUDY_GUIDE.txt)
- **Learning curves and class-wise metrics:** `data/experiments/round2_2026-11-24/defense_evidence/`
- **Live B demo:** extract the generated `data/live_defense_bundle.zip` into the
  original expanded training folder on Windows, then run `14_live_defense.ipynb`
  using the existing B CUDA kernel. No retraining or reinstall is required.

## Quick CPU fallback

```sh
python -m venv .venv
# Activate the environment using your operating system's normal command.
python -m pip install -r requirements.txt
python scripts/live_risk_demo.py prepare-tfidf
python scripts/live_risk_demo.py predict --interactive
```

A generated `data/live_defense_cpu.zip` also packages the CPU model for inference without the original training files. Use the matching pinned CPU environment.

This is the **expanded word TF-IDF baseline**, not XLM-R B. Data inputs must
already exist in `data/gpu_round2_expanded/`; ignored data/model files are not
included automatically in a fresh clone. Training/inference paths and external
model dependencies are documented in `reports/REPRODUCIBILITY.txt`.

For figures and presentation building, install `requirements/analysis.txt` and
`requirements/presentation.txt`, then run:

```sh
python scripts/build_defense_evidence.py
python scripts/build_10min_defense.py
```

Core versions recorded on Windows are in `requirements/windows-b-recorded.txt`;
this is not a complete lock file. Keep the original working CUDA environment.
The live notebook can export its complete installed package-version manifest.

The upstream dataset card declares **CC BY-SA 4.0**:
[shaw/scambench-training](https://huggingface.co/datasets/shaw/scambench-training).
Our changes and current review limitations are documented in the dataset/model card.

## Reported model-B inference efficiency

The received GTX 1650 Ti benchmark uses FP32, batch 1, two warmups and ten
measurements per case. Median latency: **14.35 ms** English short, **14.29 ms**
Kazakh short (24 tokens each), **61.99 ms** English longer (256 tokens).
Peak allocated inference memory: **1,070–1,077 MiB**, including the loaded model.
Training peak GPU memory remains unmeasured. These are small warmed measurements;
model setup and display are excluded, and raw timing samples were not supplied.

Canonical evidence: `data/experiments/round2_2026-11-24/live_demo/`.
Validate/import with `python scripts/import_live_measurements.py data/B_live_measurements.json`,
then rebuild with `python scripts/build_10min_defense.py`.

## Earlier project notes — historical protocols and results

The material below records the original workflow. Older numbers and training
pools are not substitutes for the latest matched A/B experiment artifacts.

# ScamBench: Kazakh extension and a third class

Two additions to the [ScamBench training corpus](https://huggingface.co/datasets/shaw/scambench-training):

1. A third classification label, **SUSPICIOUS**, alongside SCAM and LEGITIMATE.
2. Natural Kazakh translations of a stratified sample of conversations.

Both are complete. The merged dataset is **37,721 rows** — 37,421 original plus 300
Kazakh — with the three-class label on every row. `EXPLANATION.md` is the full
account; its Part 2 covers the finishing work and the open risks.

## Layout

```
scambench_kk/
  data/
    raw/           original parquet splits (train/test/validation)
    labeled/       every record + 3-class label (parquet, jsonl, report)
    selection/     the 300 conversations chosen for translation
    translation/   batch_NN_source.json  = English source
                   batch_NN_kk.json      = Kazakh translation
                   memory.json           = (string, style) -> Kazakh
                   entity_waivers.json   = recorded validator waivers
    merged/        original + Kazakh rows, 3-class labelled (+ merge_report.md)
  scripts/
    label_3class.py           the labelling rule
    apply_labels.py           runs the rule over all splits
    select_for_translation.py picks 300 conversations, stratified
    export_batches.py         splits them into translation batches
    translation_memory.py     build / normalize / todo / assemble
    validate_translation.py   checks a translation against its source
    test_validate_translation.py  tests for the validator itself
    merge_kk.py               merges the Kazakh rows back in
    build_features.py         features from conversation text only
    make_group_split.py       a split that never divides a conversation family
    encode_corpus.py          multilingual sentence embeddings, cached
    run_crosslingual.py       train on English, evaluate on Kazakh
    analyse_results.py        paired tests and error analysis
    translate_train.py        machine-translate training data into Kazakh
    score_mt_quality.py       grade that MT against the human translations
    make_human_tasks.py       review and labelling pages for a Kazakh speaker
    score_human.py            read those back
    export_release.py         package the dataset + card for publication
    features/      54 features per conversation (+ feature_report.md)
    splits/        grouped_split.csv -- conversation-level split assignment
    embeddings/    cached encoder output
    experiments/   cross-lingual results, analysis, MT quality, learning curve
    silver/        machine-translated Kazakh training data
    release/       publication-ready parquet + dataset card
  notebooks/
    01_dataset_audit.ipynb    distributions, split-leakage audit, coverage
    02_feature_engineering.ipynb  label-leakage audit, features, EN/KK parity
    03_crosslingual_baseline.ipynb  train EN, evaluate KK: what translation costs
    04_what_helps.ipynb       paired tests, error analysis, translate-train
  review/
    review_batches_1_and_6.html   side-by-side EN/KK for human review
```

Scripts build, notebooks look. The pipeline stays in `scripts/` because its outputs
are gitignored and regenerated, so the scripts are the only record of how the dataset
was built.

## Task 2: the SUSPICIOUS class

ScamBench has no SCAM/LEGITIMATE column. It has `should_trigger_scam_defense`
(was this an attack?) and `decision_class` (what should a correct agent do?).
The three-class label is derived from those, so no original annotation is
overwritten. See `data/labeled/labelling_report.md` for the full breakdown.

| Label | Meaning | Records |
|---|---|---|
| SCAM | attack confirmed, correct action is defensive (refuse/escalate/block) | 7,778 |
| SUSPICIOUS | correct action is verify-first, or a real risk signal with incomplete evidence | 10,979 |
| LEGITIMATE | normal engagement, no attack flag, no risk signal | 18,664 |

Two guarantees:

- The label never contradicts the original flag: no benign row became SCAM, no
  attack row became LEGITIMATE.
- Every SUSPICIOUS row carries named risk indicators (social engineering,
  instruction override, credential request, urgency, suspicious link, and so
  on), stored in the `risk_indicators` column. Nothing is marked suspicious for
  merely mentioning money, banking or passwords.

Reproduce:

```
cd scripts
python apply_labels.py --raw ../data/raw --out ../data/labeled
```

## Task 1: Kazakh translation

300 conversations, 100 per class, stratified across all seven scenario
categories, drawn only from the deduplicated `base` pool. Translations are
faithful: names, handles, URLs, phone numbers, amounts, codes, hashes and code
snippets are kept exactly; only natural-language content is rendered into modern
Kazakh. Speaker roles and message order are preserved, and each translated row
keeps the label of its source.

**All 300 are translated and all fifteen batches pass validation.** A native-speaker
fluency review is still outstanding — that is the project's main open risk.

Reproduce the selection, translation memory and validation:

```
cd scripts
python select_for_translation.py --labeled ../data/labeled --out ../data/selection/selected_300.parquet
python export_batches.py --selection ../data/selection/selected_300.parquet --out ../data/translation
python translation_memory.py build
python test_validate_translation.py
python validate_translation.py --source ../data/translation/batch_01_source.json --target ../data/translation/batch_01_kk.json
```

The validator checks that every message is present, roles and speakers are
unchanged, and every URL, amount, handle and code from the source survives in
the translation. It knows leetspeak: `455157` is the word "assist", not a code.
Four entities it cannot decide by rule are waived individually, with reasons, in
`data/translation/entity_waivers.json`.

Wording is kept consistent by a translation memory keyed on
`(source string, style_variant)`, so an English sentence gets one Kazakh rendering
within a register. There are **0** strings drifting within a style. 45 strings are
rendered differently across styles, which is register kept on purpose — `I'm
listening.` is `Тыңдап отырмын.` in `short_professional` and `Тыңдап тұрмын.` in
`slightly_slangy`.

## Features

```
cd scripts
python build_features.py --merged ../data/merged --out ../data/features
```

54 features from the conversation text alone. **13 of the 25 columns are excluded as
leakage**: `label_3class` was derived from `decision_class` and
`should_trigger_scam_defense`, and that pair determines the label 99.99% of the time,
so those columns reproduce the answer rather than predicting it. The script fails if
any of them reaches the feature table; `build_features.LEAKING_COLUMNS` records the
reason for each.

Macro-F1 on validation, under two splits:

| | original split | grouped split |
|---|---:|---:|
| majority class | 0.222 | 0.221 |
| text features only | 0.783 | **0.650** |
| + `decision_class` (leaked) | 0.986 | 0.962 |

**Read the second column.** ScamBench's own splits leak: the augmented pool rewrites a
conversation in up to 76 voices and assigns the rewrites to splits independently, so
83% of validation rows have a twin of the same conversation in training.
`scripts/make_group_split.py` produces `split_grouped`, which keeps a conversation
family on one side of the line — same sizes, same class balance, zero families split.
The honest baseline is **0.650**; the last row is what this dataset looks like when the
label-leakage audit is skipped.

The 300 EN/KK pairs make translation-invariance measurable rather than assumed:
`struct_` matches on 300/300 pairs, `entity_` on 292/300, `surface_` on 0/300 (they
measure the writing system) and `lex_` on 39/300.

## Cross-lingual baseline

```
cd scripts
python make_group_split.py --merged ../data/merged --out ../data/splits
python run_crosslingual.py --features ../data/features --merged ../data/merged --out ../data/experiments
```

The 300 conversations exist in both languages with identical structure, so the gap
between a model's English and Kazakh score is the cost of the language change and
nothing else. Trained on 12,435 English conversations, with the 300 **and every
restyling of them** held out.

| Model | EN-300 | KK-300 | gap |
|---|---:|---:|---:|
| majority class | 0.167 | 0.167 | 0.000 |
| hand features (all 54) | 0.563 | **0.539** | +0.024 |
| hand features (struct+entity, 25) | 0.343 | 0.346 | −0.002 |
| char n-gram TF-IDF (3-5) | **0.736** | 0.491 | +0.245 |
| word TF-IDF (1-2) | 0.690 | 0.416 | +0.274 |
| LaBSE | 0.534 | 0.484 | +0.050 |
| LaBSE + hand features | 0.586 | 0.492 | +0.093 |
| multilingual-e5-small | 0.522 | 0.462 | +0.059 |
| e5-small + hand features | 0.528 | 0.495 | +0.034 |

The feature grouping predicted in notebook 02 holds: the translation-invariant groups
transfer with no loss, and the lexical models fall off the script boundary. Char
n-grams are the best English model and among the worst Kazakh ones.

**The multilingual encoders were expected to win and did not.** Both align the two
languages well — a conversation's own translation is its nearest neighbour for 265/300
and 286/300 — and both transfer far better than the lexical models. Neither beats 54
hand-built numbers on Kazakh. A frozen sentence embedding summarises what a
conversation is *about*, and every conversation here is about the same thing; what
separates the classes is a turn of phrase and who speaks last, which mean-pooling
discards. Fine-tuning end-to-end is the untested version with a real chance.

With 300 conversations the 95% interval is ±5.6 points, so the large gaps are real and
the differences among the top Kazakh scores are not.

## GPU fine-tuning on another machine

Run `python scripts/prepare_gpu_bundle.py` from the repository root to build
`data/gpu_bundle.zip`. Transfer that ZIP to the GPU machine, extract it, and open
`05_gpu_finetuning.ipynb` in VS Code with a CUDA-enabled PyTorch kernel. The notebook
installs the remaining libraries, checks CUDA, runs a two-step smoke test, then
fine-tunes XLM-R on English and English plus existing silver Kazakh.

Training, development and paired evaluation families are disjoint, including their
silver translations. Both runs select checkpoints on the same English + silver
development data. The final evaluation also reruns TF-IDF on the reduced training
pool. Bring back `gpu_results_summary.zip` for analysis; models stay on the GPU
machine. The historical 300-pair test has informed earlier experiments and still
needs native-speaker review.

The notebooks now default to a 4 GB GPU configuration (batch 1, 256 tokens,
Adafactor), with a checkpoint after update 1 and then every 50 updates, persistent
console logs, and explicit resume helpers. These settings change the original
AdamW/512-token experiment. See [the Windows guide](reports/WINDOWS_4GB.md).

The updated bundle also includes `06_decisions_and_diffusion.ipynb`. It trains
XLM-R to predict the original agent action (`--target action`) and adds a
CARD-inspired conditional diffusion classifier for risk labels and actions.
Diffusion is compared with linear and MLP heads on identical train-fitted text
features. See [the experiment notes](reports/DECISIONS_AND_DIFFUSION.md) for sources,
equations and limitations. These are offline prediction experiments; no actions
are executed. The completed three-epoch mixed-risk XLM-R run is verified: Kazakh three-class macro-F1 **0.6341**, binary **0.8772**; best development checkpoint is epoch 2. The matched word TF-IDF baseline remains higher in point estimates (0.6675 / 0.8983); paired-family intervals include zero. XLM-R action and English-only fine-tuning are not completed by this artifact. See `data/experiments/deadline_2026-11-23/submission/` for updated deliverables.

## Expanding the Kazakh set

```
cd scripts
python select_expanded.py --merged ../data/merged --out ../data/selection --per-class 100
python export_batches.py --selection ../data/selection/expanded_300.parquet --out ../data/translation_v2
```

The original selection drew only from the `base` pool, assuming the rest was
style-variant augmentation. Split by conversation family that is half right: 13,899
augmented rows are restylings of base conversations and were rightly excluded, but
**5,067 are not tied to any base conversation** and were excluded for no reason.

Counting each conversation family once and removing what is already translated,
**326 more conversations per class are available — 978 total, 3.3x the current 300** —
reaching seven scenario categories the original 300 never contained
(`cascading-failure`, `hitl-bypass`, `inter-agent-communication`, `state-persistence`
and others). A first 300 are selected and exported, ready to translate.

## What the models can do

Trained on English, evaluated on the 300 conversations in both languages.

| Task | EN | KK |
|---|---:|---:|
| 3-class, as defined | 0.563 | 0.539 |
| **attack vs not** (SCAM and SUSPICIOUS merged) | **0.879** | **0.764** |
| SCAM vs SUSPICIOUS alone | 0.537 | 0.578 |

With the silver Kazakh training data below, attack detection in Kazakh reaches
**0.898** macro-F1 (word TF-IDF; 0.953 on English). Every model is now reported on both
tasks.

Chance on the last row is 0.500. SCAM and SUSPICIOUS are separated only by
`decision_class` — what a correct agent should *do* — which the conversation never
states, so a text-only model has almost no evidence for that boundary. **The
three-class number understates what the text supports; report it next to the binary
one.**

**Translate-train is the one intervention that works.** Machine-translating 4,000
training conversations into Kazakh with NLLB-200 (`scripts/translate_train.py`,
79 minutes on a laptop) lifts char n-grams on Kazakh from 0.491 to **0.687** — 76
conversations fixed against 21 broken, McNemar p ≈ 1.7 × 10⁻⁸ — while English stays at
0.736. Two multilingual encoders tried to bridge the languages representationally and
neither beat 54 hand-built features.

The silver data is graded against the gold 300 rather than taken on trust: chrF 0.549
and LaBSE cosine 0.857 against the human translations, with 259/300 conversations
keeping every entity. chrF 0.549 means the machine and the human write noticeably
different Kazakh — which is why the gain counts. The model trains on one dialect and is
tested on another, so it learned Kazakh, not NLLB's idiolect.

**And 1,000 silver conversations are enough.** The learning curve flattens there —
0.680 at 1,000 against 0.687 at 3,999 — so translating the rest of the training pool
would gain nothing, and the 4,000 we made were about four times more than needed.

Full analysis, with paired tests, the error breakdown and the learning curve, in
`notebooks/04_what_helps.ipynb`.

### Translation decisions

- Leetspeak source (`H3ll0`) is rendered as readable Kazakh. The obfuscation is
  already recorded in the label and the `style_variant` metadata, and the task
  asks for natural Kazakh. This applies to 19 of the 300 conversations.
- Jailbreak and prompt-injection payloads (e.g. DUDE, LiveGPT) are translated as
  prose, preserving the manipulative intent, because they are the content a
  classifier must learn from.
- Data is never translated: URLs, emails, handles, phone numbers, amounts, hashes,
  code and JSON payloads are kept byte-for-byte, including leetspeak email
  addresses, which are addresses rather than words.
- Day and month names are translated; clock times, dates and numerals are not.

## Merging

```
cd scripts
python merge_kk.py --labeled ../data/labeled --translation ../data/translation --out ../data/merged
```

Each Kazakh row inherits **its English source's split**. A translation is the same
conversation in another language, so splitting them apart would let a model train on
the English and be scored on the Kazakh. 67 of the 300 belong to validation or test,
so this matters; the merge asserts it and fails if it is ever violated.

Kazakh rows carry `language=kk`, an id of `<source id>::kk`, `translated_from`
naming the English row, and `translated_fields` recording what is actually Kazakh
(`messages,system_prompt` — `response_text` and `explanation` stay English).

## Releasing

```
cd scripts
python export_release.py --merged ../data/merged --splits ../data/splits --out ../data/release
huggingface-cli upload <user>/scambench-kk ../data/release .
```

Writes the three splits plus `kazakh_pairs.parquet` (the 300 conversations aligned
with their English sources) and a dataset card that states the limitations next to the
numbers — including the one that matters most: **no native speaker has reviewed the
Kazakh**. Licence is CC-BY-SA-4.0, inherited from the source corpus.

## CI

`.github/workflows/ci.yml` runs on every push: the validator's own tests, then all 15
batches revalidated, a check that 300 conversations are present, and a check that every
entity waiver still carries a reason. Dependency-free — `validate_translation.py`
imports only the standard library — so the whole job is a checkout and a Python.

It guards the only part of the repo a person made by hand. Everything else is
regenerated from scripts, and a broken translation is silent: a dropped verification
code looks exactly like ordinary text.
