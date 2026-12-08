# SCAMBENCH-KK — REFINED 10-MINUTE DEFENSE SPEECH

*Updated 6 December 2026*

13 main slides + 6 technical backups. Planned main duration: 600 seconds, including 40 seconds of live interface operation.
Main narration: 1154 written words, approximately 123.6 words/minute across the 560-second narration budget.
Rehearse with a stopwatch. Read SAY only. Cues, timings and backup answers are not spoken during the main defense.
Fresh review/evaluation is deferred. Historical test results and Round 3 development findings are separate.

## Slide 1 — ScamBench-KK: conversation risk in English and Kazakh

**Timing:** 0:00–0:30 (30 seconds)

> **Cue:** Keep the opening brief. Point to the project purpose, then define the outputs on slide 2.

**Say:**

Good afternoon. ScamBench-KK studies conversation-risk classification in English and Kazakh. We built a reproducible research pipeline and a local interface, then compared a strong lexical baseline with multilingual transformers and conditional label diffusion. The recent stage tested whether extra data or more context actually helped. I will distinguish historical test results from the new development experiments throughout the presentation.

## Slide 2 — Risk labels and source-action prediction

**Timing:** 0:30–1:10 (40 seconds)

> **Cue:** Name each risk class. Explain that binary and three-class F1 answer different questions.

**Say:**

The primary task assigns LEGITIMATE, SUSPICIOUS or SCAM. These labels come from documented rules applied to source attack flags and recorded actions. They are not independent human judgments of every example. Macro-F1 averages class-level F1 equally, while accuracy counts correct predictions. For binary reporting, we merge SUSPICIOUS and SCAM into ATTACK after predicting the three classes. Separately, action prediction learns recorded categories such as verification or refusal. The prototype predicts those categories and does not execute them.

## Slide 3 — Data, silver translation and family-safe splits

**Timing:** 1:10–2:00 (50 seconds)

> **Cue:** Emphasize families rather than individual rows. Do not call the Kazakh reference perfect gold.

**Say:**

The cleaned base contains 11,173 English and 3,579 translated Kazakh training conversations. We call the translations silver data because they inherit source labels without complete human review. Restylings of one conversation can share meaning despite different wording. An earlier audit found training-family counterparts for 83 percent of the original validation rows. We therefore grouped related families and translations together, and later removed overlapping training families after exact-text checks. Development contains 1,208 English and 399 silver conversations. The historical reference test contains 300 aligned examples in each language, representing 273 families. Those test results have already influenced development.

## Slide 4 — Two classifier paths for the same conversation

**Timing:** 2:00–3:00 (60 seconds)

> **Cue:** Trace each branch separately. Explain tokens versus words and the omitted middle.

**Say:**

We compare two alternative risk classifiers. TF-IDF converts word and phrase counts into weighted sparse features, and a linear support-vector classifier learns class boundaries. It sees the whole flattened conversation. XLM-R instead tokenizes the text into multilingual subwords. Our usual input keeps at most 256 tokens, taking the beginning and end when the conversation is longer. Its twelve bidirectional encoder layers build contextual representations. Self-attention relates the available tokens. Attention masks distinguish padding from retained content. Removed middle tokens remain unavailable, even to a multilingual encoder. The first token then passes through dropout, a dense layer, tanh and a three-class output layer. We fine-tune the encoder and head using cross-entropy, updating about 278 million parameters. These are separate backends, not an automatic ensemble. Normalized class scores are not automatically calibrated probabilities.

## Slide 5 — Action prediction and conditional label diffusion

**Timing:** 3:00–3:50 (50 seconds)

> **Cue:** Keep the mechanism at a high level. Use backup 16 for the residual equation and richer-feature results.

**Say:**

We also implemented the requested decision-making direction as source-action classification, and tested conditional label diffusion. A guidance MLP predicts a class distribution. During diffusion training, we add Gaussian noise to the difference between the one-hot label and that guidance, then train a denoiser to predict the noise. Inference uses no reference label. It starts from noise, runs 100 reverse steps and aggregates eight samples. With matched compressed word features, diffusion reached Kazakh risk F1 of 0.513, compared with 0.547 for the MLP. Richer-feature risk comparisons did not establish a diffusion advantage. The action results have limited category coverage.

## Slide 6 — Historical reference results: A, B and matched TF-IDF

**Timing:** 3:50–4:45 (55 seconds)

> **Cue:** Read only the key Kazakh values aloud. State the interval caveat and point to English for completeness.

**Say:**

Models A and B use the same XLM-R architecture. A uses the clean base pool. B adds 651 English and 651 translated Kazakh examples, increasing training rows by about nine percent. On the historical Kazakh reference, macro-F1 rises from 0.6367 for A to 0.7175 for B. The matched expanded TF-IDF baseline reaches 0.7051. B’s small lead over that baseline remains uncertain under paired family resampling. Its binary F1 is also below TF-IDF. These results support comparing against a strong matched baseline rather than equating complexity with improvement. Because this reference test has been repeatedly consulted, the findings remain exploratory.

## Slide 7 — Local interface and conversation inspection

**Timing:** 4:45–5:50 (65 seconds, including 40 seconds of live operation)

> **Cue:** Reserve 40 seconds for operation. Initialize the model before the defense. If the CPU baseline is active, name it accurately. Do not grade a benign prefix against the final attack label.

**Say:**

The local interface shows the active backend, risk prediction, scores and input processing. I will enter a conversation and inspect the result. The badge identifies whether TF-IDF or XLM-R is active. XLM-R can also show tokenization and truncation. A wrong prediction remains a visible failure case. The notebook and CLI provide alternative interfaces.

## Slide 8 — Round 3: fixed-budget controlled experiments

**Timing:** 5:50–6:40 (50 seconds)

> **Cue:** Explain accumulation before reading the controls. Curve labels must distinguish logged training loss from full-development selection metrics.

**Say:**

The recent stage asks a narrower question: under the same optimization budget, which changes help? We froze the data files and model revision, then trained four pools for 1,000 optimizer updates each. They contain the base alone, English additions, Kazakh additions, or both. All use batch one, accumulation 32, Adafactor and the same learning-rate schedule. These runs used the four-gigabyte laptop. Development selects checkpoints every 250 updates. We then repeat promising data arms across seeds and test input formats separately. This controls update counts, although it does not equalize tokens or runtime. Crucially, Round 3 uses development data only and does not report a new test score.

## Slide 9 — Additional data did not improve every outcome

**Timing:** 6:40–7:25 (45 seconds)

> **Cue:** Identify SD as sample SD. Do not imply the error bars establish an independent held-out difference.

**Say:**

At seed 42, English additions have a tiny pooled lead, while Kazakh-only and combined additions score lower. That single run is insufficient for a stable conclusion. We therefore retain seeds 42, zero and one for the base and English-addition arms. Mean development F1 is about 0.920 for base and 0.916 with English additions. The standard deviations describe variation across those three runs, not confidence intervals. English additions reduce attack misses but increase Kazakh false alarms. We keep this trade-off instead of declaring a universal winner from one metric or selecting the best seed.

## Slide 10 — Speaker tags and longer input did not improve the screen

**Timing:** 7:25–8:10 (45 seconds)

> **Cue:** Point out that role tags improve misses but worsen false alarms. Do not say every class worsened under 512.

**Say:**

Next, we tested context changes on the same base and seed. Explicit speaker tags scored slightly below contents-only input. Increasing the cap from 256 to 512 reduced truncated development conversations from 974 to 483, but macro-F1 fell to 0.8971. Attack misses increased from 31 to 40, and false alarms from four to sixteen. The memory smoke passed, so the longer model did fit the laptop. However, fitting and retaining more text did not produce a better result under this budget. One seed cannot establish that speaker roles or longer context are generally harmful.

## Slide 11 — Crossover: each checkpoint prefers its original input cap

**Timing:** 8:10–8:55 (45 seconds)

> **Cue:** Explain rows as training and columns as evaluation. Read the best cell and crossed-cap direction, not every decimal.

**Say:**

To separate input sensitivity from another training run, we evaluated both saved checkpoints at both caps without updating parameters. The original-cap predictions reproduced the saved references exactly. For each checkpoint, changing the evaluation cap reduced three-class F1. The 256-trained model evaluated at 256 remained highest, at 0.9168. FP32 gave the same pooled ordering. This shows sensitivity within these two fitted models. It does not identify a general causal effect of training length. We therefore retain the saved 256-token preprocessing and close the context experiments rather than launching another training run.

## Slide 12 — Failure cases and limits of the evidence

**Timing:** 8:55–9:35 (40 seconds)

> **Cue:** Explain strict-class versus binary errors using the SCAM row. Identify diagnostics as authored cases.

**Say:**

Important weaknesses remain. Historical Model B recognizes only 43 of 100 Kazakh SCAM cases as SCAM; many become SUSPICIOUS. That can look better after binary merging while strict separation remains weak. The authored replay also retains benign security false alarms and missed gradual escalation. These examples illustrate behavior but are not independently labeled accuracy evidence. Translation quality and source-derived labels remain uncertain. The historical test has influenced development, and Round 3 repeatedly uses the same development set. We have deferred fresh reviewed evaluation, so we cannot claim independent confirmation or deployment reliability.

## Slide 13 — Conclusion and current research decision

**Timing:** 9:35–10:00 (25 seconds)

> **Cue:** Finish at the time limit. Backups are for questions only.

**Say:**

We built a working classification pipeline and verified its experiments across two machines. Expansion improved historical XLM-R relative to A, while TF-IDF remained competitive. The controlled follow-up did not justify more context training. We retain the 256-token reference and preserve negative results. Independent review and fresh evaluation remain future work. Thank you.

## Technical backups

### Backup 14 — Technical backup: architecture and training selection
> **Cue:** Use when asked about gradient accumulation, optimizer, loss, schedules or checkpoint selection.

**Say:**

XLM-R base has twelve encoder layers, twelve attention heads per layer, hidden width 768 and feed-forward width 3,072. The first-token classification head uses dense, tanh and dropout layers. We fine-tune all configured parameters with cross-entropy. Historical A and B used an eight-epoch upper bound and early stopping with patience two. B restored checkpoint 2508 near epoch five after stopping near epoch seven. Round 3 instead uses a fixed 1,000-update budget, with selection at 250, 500, 750 and 1,000. Training loss and validation macro-F1 must be labeled as different quantities.

### Backup 15 — Technical backup: historical Kazakh class-wise results
> **Cue:** Explain support and the difference between precision, recall and F1.

**Say:**

Read the confusion matrix by reference rows and predicted columns. Model B correctly predicts 93 legitimate, 84 suspicious and 43 scam cases. SCAM precision is 0.7544, recall 0.43 and F1 0.5478, with support 100. Averaging class F1 values gives 0.7175, whereas accuracy is 0.7333. Binary merging detects 181 of 200 attacks, misses nineteen and falsely flags seven of one hundred legitimate examples. These statistics describe different decisions and should not replace each other.

### Backup 16 — Technical backup: conditional label diffusion
> **Cue:** Clarify that the model generates label representations, not conversation text or images.

**Say:**

The guidance network maps train-fitted features to a class distribution. We freeze it before diffusion. With a one-hot target y, the clean residual is y minus the guidance distribution. At a sampled timestep, the training process mixes that residual with Gaussian noise. A conditional denoiser predicts the added noise using the text features, residual, guidance and timestep. Noise prediction uses mean squared error. At inference, no target label is available: we reverse denoise random residuals and vote over eight samples. Across the tested matched feature pairs, diffusion did not establish a risk-classification advantage over the MLP.

### Backup 17 — Technical backup: ranking, calibration and binary policy
> **Cue:** Use if asked about ROC, precision-recall curves, softmax scores, confidence or thresholds.

**Say:**

ROC-AUC and average precision evaluate ranking as a score threshold varies. The positive class is the merged ATTACK category, and the ranking score sums normalized suspicious and scam scores. Average precision uses the stepwise implementation. Our primary binary decision still merges the three-class argmax; a summed score is not that decision rule. Later temperature scaling reduced historical probability losses but did not change three-class argmax. A development-selected threshold had mixed historical outcomes and remains inactive in the interface. Neither ranking performance nor normalization alone establishes calibrated probabilities.

### Backup 18 — Technical backup: runtime, memory and numerical precision
> **Cue:** Always name model, dtype, device and measurement scope before comparing numbers.

**Say:**

Historical B inference was measured in FP32 on the GTX 1650 Ti using batch one, two warmups and ten measured requests. Median short-input latency was about fourteen milliseconds, and the longer retained input took about sixty-two. Its inference allocation was roughly 1,070 to 1,077 MiB. Historical B training peak memory remains unmeasured. The new 512-token run separately measured 3,908 MiB reserved during training. Round 3 retained BF16 autocast for comparison, although the native BF16 capability check was false. Native acceleration is therefore not claimed. Diagnostic crossover cell timings are not substitutes for this warmed latency benchmark.

### Backup 19 — Technical backup: data provenance and evaluation status
> **Cue:** Use when asked whether the evaluation is fresh, independently annotated or free from every possible paraphrase.

**Say:**

Our risk classes are derived from source attack and action annotations. The cleaned family split and text-duplicate removal reduce leakage, but do not eliminate every hidden relationship or annotation issue. The historical English and Kazakh reference rows are paired, with one hundred examples per class and language. Silver development is machine-translated and can differ from that reference distribution. Every Round 3 score shown in the main presentation is development-only. Human review packages exist, but no independent review is complete. The fresh pilot consists of unlabeled assistant-authored cases, and fresh evaluation is deferred. No synthetic pilot is represented as a new validated benchmark.
