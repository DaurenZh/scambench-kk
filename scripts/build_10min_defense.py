"""Build a timed defense and evidence pack against the supplied two-page rubric."""
import csv
import hashlib
import json
import pathlib
import shutil
import zipfile

from docx import Document
from docx.shared import Inches as DocInches
from pptx.util import Inches,Pt
from build_detailed_presentation import Deck,TEAL,BLUE,GRAY

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/round2_2026-11-24'
EVIDENCE=RUNS/'defense_evidence'
OUT=RUNS/'submission_10min'
UPDATED='29 November 2026'


def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
 OUT.mkdir(exist_ok=True);D=Deck();script=[];clock=0
 metrics=list(csv.DictReader((EVIDENCE/'classification_metrics.csv').open()))
 classes=list(csv.DictReader((EVIDENCE/'per_class_metrics.csv').open()))
 provenance=load(EVIDENCE/'training_efficiency_provenance.json')
 roc=load(EVIDENCE/'binary_score_metrics.json')
 efficiency=load(RUNS/'live_demo/efficiency_tfidf_local.json')
 gpu_path=RUNS/'live_demo/efficiency_B_windows.json'
 gpu=load(gpu_path) if gpu_path.exists() else None
 gpu_check=load(RUNS/'live_demo/B_measurement_verification.json') if gpu else None
 if gpu and gpu_check['model_weights_sha256']!=gpu['model']['model_weights_sha256']:
  raise ValueError('GPU benchmark identity has not passed the importer')
 if gpu and hashlib.sha256(gpu_path.read_bytes()).hexdigest()!=gpu_check['canonical_sha256']:
  raise ValueError('GPU benchmark file changed after validation')
 def S(title,subtitle,speech,seconds=0,cue='',section='',appendix=False):
  nonlocal clock
  start=clock;clock+=seconds
  record=dict(slide=len(script)+1,title=title,seconds=seconds,start_seconds=start,end_seconds=clock,
      section=section,appendix=appendix,cue=cue,speech=speech)
  script.append(record)
  notes=f"{'BACKUP' if appendix else 'TIMED MAIN'} | {start//60}:{start%60:02d}–{clock//60}:{clock%60:02d} | {seconds}s\nON SCREEN: {cue}\n\nSAY:\n{speech}"
  slide=D.slide(title,subtitle,notes,source=f'Verified artifacts | {UPDATED}',appendix=appendix)
  if not appendix:D.text(slide,f'{start//60}:{start%60:02d}–{clock//60}:{clock%60:02d}',11.2,.28,1.5,.25,10,TEAL,True)
  return slide
 def table(s,h,rows,widths=None,size=17):return D.table(s,h,rows,widths=widths,size=size)
 def tip(s,text):D.takeaway(s,text)
 def image(s,path):s.shapes.add_picture(str(path),Inches(1.59),Inches(2.03),width=Inches(10.15))
 s=S('ScamBench-KK: risk classification in Kazakh','Problem, intended users and measurable output',
  'Good afternoon. We study conversation-risk classification in Kazakh. Our intended users are researchers and students evaluating cross-lingual detection, rather than an autonomous enforcement system. The input is conversation text, and the output is LEGITIMATE, SUSPICIOUS or SCAM. We also studied source-action prediction and label diffusion. Our main comparison asks whether additional English and translated Kazakh examples improve a fine-tuned multilingual model against a strong lexical baseline. I will show the data, architecture, training evidence, errors and a live prediction.',60,'Follow input → prediction → intended use.','Problem/task')
 D.flow(s,[('Input','Conversation contents\nEnglish or Kazakh'),('Risk output','LEGITIMATE / SUSPICIOUS\nSCAM; plus class scores'),('Intended use','Research and error analysis\nNo actions executed')])
 tip(s,'Success: improve held-out macro-F1 while reporting false alarms, attack misses and uncertainty.')
 s=S('Dataset: sources, labels and fixed held-out files','Source snapshot: 37,421 rows; reference extension: 300 Kazakh conversations.',
  'The source is the processed ScamBench dataset. Our risk labels are derived from source attack flags and prescribed actions, so independent label review matters. Model A uses 14,752 clean training examples. B adds 651 English and Kazakh pairs, reaching 16,054. Development and the paired reference test stay unchanged. Each test language has 100 examples per class. Silver means machine-translated text with inherited labels; automatic checks do not establish semantic correctness.',40,'Point to A/B counts and the unchanged reference pairs.','Data/preprocessing')
 table(s,['Partition','A','B'],[['Train EN + silver KK','11,173 + 3,579','11,824 + 4,230'],['Development EN + silver KK','1,208 + 399','unchanged'],['Reference EN / KK','300 / 300','unchanged'],['Training class counts in B','LEGIT 6,434','SUSP 4,685 / SCAM 4,935']],widths=[5.2,3.45,3.45],size=16)
 tip(s,'Upstream card: CC BY-SA 4.0. Paired test: 273 families; human translation/label review pending.')
 s=S('Preprocessing, tokenization and leakage controls','Explain the actual pipeline: no unimplemented stemming or stop-word removal.',
  'We join message contents with newlines. We do not explicitly add speaker-role tags or perform stemming or stop-word removal. XLM-R uses subword token IDs, a sequence limit of 256 and attention masks. For long inputs it retains the beginning and end and drops the middle. We pad to a multiple of eight when needed; attention masks distinguish real tokens from padding. Families stay within one partition, and overlapping training families were removed after exact and whitespace-normalized text checks. Near-duplicate screening remains heuristic.',50,'Trace contents → IDs/mask → bounded input; mention families and residual near-duplicate risk.','Data/preprocessing')
 D.flow(s,[('Contents','Messages in order\nNo label metadata'),('Subword tokens','Vocabulary 250,002\nIDs + attention mask'),('Model input','At most 256 tokens\nHead + tail; middle omitted')])
 tip(s,'185/300 Kazakh test inputs are truncated; this has not been established as the cause of errors.')
 s=S('XLM-R base: trainable encoder and classification head','12 encoder layers • 12 attention heads/layer • hidden width 768',
  'We fine-tune pretrained XLM-R base rather than training a language model from scratch. Subword embeddings enter twelve encoder layers, each with twelve self-attention heads and a feed-forward block. Token representations have width 768; the feed-forward intermediate width is 3,072. The first contextual token goes through dropout, a 768-to-768 linear layer, tanh, dropout and a three-class output layer. Cross-entropy trains the encoder and head. The configured classifier has about 278 million parameters. Softmax-normalized outputs are not automatically calibrated probabilities.',65,'Trace the diagram, name the layers, then the output activation and loss.','Architecture')
 D.flow(s,[('Embeddings','Token + position vectors\nWidth 768'),('Encoder × 12','12 attention heads/layer\nFeed-forward 768→3072→768'),('Risk head','First token → 768 → tanh\n3 logits; cross-entropy')])
 tip(s,'Fine-tuning updates encoder and head; the model does not generate a chat response.')
 s=S('Why compare TF-IDF, neural heads and label diffusion?','A strong baseline and matched-head experiments explain the design choices.',
  'Word TF-IDF and a linear SVM form our inexpensive baseline and see the whole flattened text. Historical MLP experiments use compressed word features, richer word-and-character features, or frozen LaBSE embeddings. For diffusion, we freeze an MLP guidance model, add noise to the one-hot label residual and train a denoiser to predict that noise. Inference starts from random noise, runs 100 reverse steps and aggregates eight label samples. This generates label representations, not text. The tested diffusion heads did not establish an advantage over matched MLPs.',55,'Use the matched MLP/diffusion rows; detailed mechanics are in backup material.','Architecture')
 table(s,['Historical KK risk features','MLP macro-F1','Diffusion macro-F1'],[['Word128','.5466','.5131'],['Hybrid512','.5898','.5735'],['Frozen LaBSE + measurements','.5806','.5756']],widths=[6.1,3,3])
 tip(s,'Separate action experiment: selected sparse supported-class macro-F1 .4328; only 5/13 actions evaluated.')
 s=S('Training configuration and memory limits','Model B • GTX 1650 Ti 4 GB • fixed seed 42',
  'Both round-two runs use Adafactor, batch one and accumulation 32. The runner uses learning rate two times ten to the minus five, ten-percent warmup, linear scheduling, weight decay and dropout. Checkpointing and mixed precision reduce training memory. We allow eight epochs with patience two, selecting pooled-development macro-F1. Training took about five hours five minutes. '+('Warmed GPU inference takes about fourteen milliseconds for short inputs and sixty-two for the longer case. ' if gpu else '')+'Training peak GPU memory was not recorded.',55,'Distinguish training time, warmed inference latency and the unmeasured training peak.','Training')
 table(s,['Configuration','B setting'],[['Optimizer / learning rate','Adafactor / 2e-5 (runner setting)'],['Physical / effective batch','1 / 32 through accumulation'],['Epochs / stopping','Max 8; patience 2; epoch evaluations'],['Regularization / schedule','Dropout .1; weight decay .01; warmup .1; linear'],['Sequence length / seed','256 tokens / 42'],['Logged training runtime','18,277.7 s ≈ 5 h 5 min']],widths=[5.2,6.9],size=16)
 tip(s,'GPU median: ≈14 ms short / ≈62 ms at 256 tokens; inference allocation ≈1,070–1,077 MiB.' if gpu else 'Source-code settings and logged records are distinguished; full runtime environment is exportable.')
 s=S('Training and validation loss: measured evidence','Raw logged averages, 10-record smoothing and full-development evaluations.',
  'The blue curve summarizes logged training loss; the orange points evaluate the full development set after each epoch. They use different sample distributions, so their values are not a direct causal comparison. The restored checkpoint evaluation is shown separately and is not an eighth epoch. We use the metric curve next to explain the selected checkpoint rather than assuming the last epoch is best.',35,'Point to the legend, selected update and separate restored evaluation.','Training')
 image(s,EVIDENCE/'B_training_validation_loss.png')
 s=S('Checkpoint selection: best near epoch five','The next two epoch evaluations did not exceed development macro-F1 0.9269.',
  'Checkpoint-2508 near epoch five reaches the best development macro-F1, 0.9269. Two later epoch evaluations fail to improve it, so training stops near epoch seven and restores that checkpoint. This is consistent with our early-stopping rule. The final reference-test scores are evaluated separately.',30,'Point to epoch five; distinguish development performance from the test results.','Training')
 image(s,EVIDENCE/'B_validation_macro_f1.png')
 s=S('Held-out comparison: a meaningful matched baseline','Kazakh reference test, n=300 • macro averaging across the fixed three risk classes.',
  'B achieves macro-F1 0.7175 and accuracy 0.7333 on Kazakh. Expanded-data TF-IDF achieves macro-F1 0.7051. B also improves over A’s 0.6367, but the lead over matched TF-IDF remains uncertain. We report macro precision and recall so the aggregate is traceable. Binary reporting merges SUSPICIOUS and SCAM after three-class prediction. B’s binary macro-F1 is 0.9052, slightly below A’s 0.9117. Higher strict-class performance therefore does not mean every detection measure improved.',50,'Read accuracy, macro P/R/F1 and sample count; explain the two different binary/three-class tasks.','Evaluation')
 selected=[r for r in metrics if r['split']=='test_kk']
 table(s,['Model','Accuracy','Macro P','Macro R','Macro F1','Test n'],[[r['model']]+[f"{float(r[k]):.4f}" for k in ['accuracy','macro_precision','macro_recall','macro_f1']]+[r['test_n']] for r in selected],widths=[4.1,1.6,1.6,1.6,1.6,1.6],size=16)
 D.text(s,'A → B KK macro-F1: .6367 → .7175. B binary macro-F1: .9052; A: .9117.',.8,4.65,11.7,.8,22,TEAL,True)
 tip(s,'Accuracy is not macro-F1. Full English and class-wise results are in the evidence tables.')
 s=S('Error analysis: strict SCAM recall is still only 43%','Rows are references; columns are predictions. Inspect correct and incorrect cases.',
  'B predicts 43 of 100 reference SCAM cases as SCAM, 47 as suspicious and ten as legitimate. It misses 19 merged attacks and falsely flags seven legitimate conversations. The frozen conversation replay adds qualitative evidence: the English quoted lesson is corrected, but benign posters remain SCAM, and the English gradual attack is missed. The Kazakh gradual attack is flagged at its final turn. These authored cases are diagnostics, not a new accuracy benchmark.',40,'Read the SCAM row, then show one correction and one miss.','Evaluation')
 table(s,['Reference ↓ / predicted →','LEGITIMATE','SUSPICIOUS','SCAM'],[['LEGITIMATE',93,0,7],['SUSPICIOUS',9,84,7],['SCAM',10,47,43]],widths=[4.1,2.65,2.7,2.65],size=18)
 tip(s,'SCAM precision .7544 / recall .4300 / F1 .5478. Human label/translation review remains pending.')
 s=S('What the evidence supports — and what it does not','Historical-test reuse and single-seed coverage limit confirmation.',
  'Paired-family resampling supports B’s gain over A, with an interval from plus 0.035 to plus 0.127. Against expanded TF-IDF, the Kazakh interval includes zero. Families are separated, but the historical reference test has informed development, so these are exploratory findings. Fresh reviewed evaluation and seed replication remain necessary. We do not claim deployment reliability or a universal transformer advantage.',30,'State the fair comparison and historical-test limitation explicitly.','Evaluation')
 table(s,['KK three-class contrast','95% paired-family interval'],[['B minus A','[+.0345, +.1266]'],['B minus expanded TF-IDF','[−.0489, +.0769]']],widths=[7.1,5])
 tip(s,'No test-threshold tuning. Score-ranking ROC/AP and their definitions are in backup material.')
 s=S('Live demo: instructor-provided input → visible model output','Initialize model B before the defense. Enter a new example without retraining.',
  'I will enter a new conversation now. The local interface identifies the active model and shows its input processing, predicted class and uncalibrated scores. With XLM-R, the input panel includes token IDs, attention mask and truncation. It also reports inference timing. If the prediction is wrong, I will explain it as a failure case. The CPU baseline is explicitly identified as TF-IDF. The notebook and CLI remain available.',65,'Switch to the initialized local UI. Verify the backend badge, enter text, analyze and open Model input. Notebook 14 remains a backup. Reserve roughly 40 seconds for input/output.','Live demo/conclusion')
 D.flow(s,[('Enter text','New/instructor example\nNo training operation'),('Inspect input','Tokens, IDs and mask\nLength / truncation'),('Inspect output','Label + raw/normalized scores\nTiming; no action executed')])
 tip(s,'Reported GPU benchmark is received; rehearse a new-input demonstration separately. Scores remain uncalibrated.' if gpu else 'GPU latency and inference peak memory require the Windows measurement export; CPU timings are separate.')
 s=S('Conclusion: reproducible progress with explicit limits','Data expansion improved strict classification; remaining failures guide next work.',
  'We implemented the full pipeline and compared lexical, neural, semantic and diffusion approaches. Expansion improved XLM-R relative to A, while matched TF-IDF remains competitive. The model still has false alarms and attack misses. Our next priorities are independent review, fresh family-safe confirmation and controlled replication. Thank you.',25,'Finish at 10:00; use the following slides only for technical questions.','Live demo/conclusion')
 D.card(s,'Main result','A → B KK macro-F1\n.6367 → .7175',.65,2.4)
 D.card(s,'Fair baseline','Expanded TF-IDF .7051\nNo established KK B lead',4.8,2.4)
 D.card(s,'Next evidence','Review and fresh evaluation\nMore fixed seeds\nControlled context tests',8.95,2.4)
 tip(s,'Explain task, data, architecture, training, evaluation and failure cases independently.')
 assert clock==600
 # Backup slides: do not add these to the main 10-minute narration.
 s=S('Class-wise precision, recall and F1','Backup • XLM-R B on the Kazakh reference test.',
  'SCAM is the weakest strict class. Macro-F1 gives it equal weight rather than hiding it behind the stronger legitimate category.',cue='Explain precision versus recall and the weak class.',appendix=True)
 table(s,['Class','Precision','Recall','F1','Support'],[[r['label']]+[f"{float(r[k]):.4f}" for k in ['precision','recall','f1']]+[r['support']] for r in classes if r['split']=='test_kk' and r['model']=='XLM-R B'],widths=[4.1,2,2,2,2],size=18)
 s=S('Binary ranking: ROC-AUC and average precision','Backup • ATTACK is the positive label; no new threshold selected on the test.',
  'The ranking score sums normalized SUSPICIOUS and SCAM scores. Average precision is the stepwise AP implementation, not trapezoidal PR area. These ranking metrics do not replace our merged-argmax binary decisions or establish calibration.',cue='Distinguish a ranking curve from a fixed operating decision.',appendix=True)
 table(s,['Split / n','ROC-AUC','Average precision'],[[n+' / '+str(r['test_n']),f"{r['roc_auc']:.4f}",f"{r['average_precision']:.4f}"] for n,r in roc.items()],widths=[6.1,3,3])
 tip(s,'Primary binary output merges three-class argmax, rather than thresholding aggregate attack score at .5.')
 s=S('Efficiency: measured values and honest gaps','Backup • no substitution of baseline CPU timing for B GPU timing.',
  ('The Windows benchmark matches B’s weight fingerprint and uses FP32 on the GTX 1650 Ti. Short inputs are padded to 24 tokens and take about fourteen milliseconds; the longer input retains 256 tokens and takes about sixty-two. Each case has two warmups and ten measured requests. Allocation includes the loaded model; reserved memory is different. Setup and display are excluded. Raw timing samples were not supplied, so the quantiles are reported summaries. Training peak memory remains unmeasured.' if gpu else 'The measured local timings are the expanded TF-IDF baseline on this CPU. B GPU latency is pending. Training peak GPU memory was not recorded.'),cue='Read model/device, warmup, dtype and memory scope before the numbers.',appendix=True)
 if gpu:
  table(s,['Case','Tokens','Median ms','p95 ms','Alloc. MiB','Reserved MiB'],
    [[r['case'],r['used_tokens'],f"{r['median_ms']:.2f}",f"{r['p95_ms']:.2f}",f"{r['allocated_MiB']:.1f}",f"{r['reserved_MiB']:.0f}"] for r in gpu_check['measurements']],
    widths=[3.1,1.2,1.8,1.8,2,2.2],size=15)
  D.text(s,'Batch 1 • 2 warmups • 10 samples • synchronized CUDA • FP32',.8,5.0,11.6,.7,19,TEAL,True)
  tip(s,'Setup ≈15.06 s excluded. Inference allocator peaks include weights; training peak is unmeasured.')
 else:
  rows=[['B GPU inference latency','not measured here','Windows export pending'],['B training peak','not measured','not inferred from capacity']]
  rows += [['TF-IDF CPU: '+r['case'],f"{r['median_ms']:.3f} ms median",f"{r['p95_ms']:.3f} ms p95"] for r in efficiency['measurements']]
  table(s,['Measurement','Value','Scope'],rows,widths=[5.3,3.1,3.7],size=15)
 s=S('Reproducibility and model loading','Backup • code, hashes, checkpoints, dependencies and live-input commands.',
  'The returned B logits reproduce all 600 saved labels. B weights remain on Windows; local checks validate metadata and predictions rather than replaying those weights. Dependency files separate CPU and CUDA setups. The live notebook exports installed version records and measured inference efficiency.',cue='Open the named code/config/evidence file if asked.',appendix=True)
 table(s,['File / command','Purpose'],[['scripts/train_transformer.py','Encoding, training and reference evaluation'],['scripts/live_risk_demo.py','Visible input processing, prediction and benchmark'],['defense_evidence/','Loss/metric plots and class-wise CSVs'],['reports/REPRODUCIBILITY.txt','Setup, data, train/eval, checkpoint loading'],['requirements/','Recorded/pinned direct package versions']],widths=[6.1,6],size=16)
 s=S('Historical experiments and full technical backup','Backup • preserve negative results and source attribution.',
  'The detailed 28-slide presentation, study guide and report are included separately. They cover diffusion architecture, semantic-feature seeds, the A-model blend and the complete frozen-case replay. The source card declares CC BY-SA 4.0; model and dataset dependencies have separate upstream notices.',cue='Use detailed presentation or study guide for extended questions.',appendix=True)
 table(s,['Reference','Link / artifact'],[['Dataset','https://huggingface.co/datasets/shaw/scambench-training'],['CARD','https://arxiv.org/abs/2206.07275'],['LaBSE','https://aclanthology.org/2022.acl-long.62/'],['XLM-R','https://huggingface.co/FacebookAI/xlm-roberta-base']],widths=[3.1,9],size=15)
 D.p.save(OUT/'ScamBench_KK_10min.pptx')
 speech=f'10-MINUTE DEFENSE SCRIPT — {UPDATED}\nPlanned main total: exactly 600 seconds, including live operation.\nSlides 1–13 are main; later slides are backup. Rehearse with a stopwatch.\nRead SAY; cues are not spoken. All team members must know the entire pipeline.\nIf the instructor uses this time for questions, shorten narration; do not exceed the team limit.\n\n'
 for r in script:
  a=r['start_seconds'];b=r['end_seconds']
  speech+=f"{'BACKUP' if r['appendix'] else 'SLIDE'} {r['slide']} — {r['title']}\n"
  if not r['appendix']:speech+=f"{a//60}:{a%60:02d}–{b//60}:{b%60:02d} ({r['seconds']} seconds) | {r['section']}\n"
  speech+=f"[On screen: {r['cue']}]\n\nSAY:\n{r['speech']}\n\n"
 (OUT/'defense_speech.txt').write_text(speech);(OUT/'presentation_speaker_notes.txt').write_text(speech)
 (OUT/'timing_and_script.json').write_text(json.dumps(script,ensure_ascii=False,indent=2))
 # Keep a detailed reference deck alongside the timed version, not in its main narration.
 shutil.copy2(RUNS/'submission/ScamBench_KK_presentation.pptx',OUT/'Detailed_backup_presentation.pptx')
 for name in ['MODEL_STUDY_GUIDE.txt','defense_questions.txt']:
  shutil.copy2(RUNS/'submission'/name,OUT/name)
 for name in ['REPRODUCIBILITY.txt','DATASET_MODEL_CARD.txt']:
  shutil.copy2(ROOT/'reports'/name,OUT/name)
 shutil.copy2(ROOT/'reports/DEFENSE_RUNBOOK.txt',OUT/'DEFENSE_RUNBOOK.txt')
 with (OUT/'defense_questions.txt').open('a') as f:
  f.write('''

11. What do token IDs, padding and attention masks mean?
IDs index the subword vocabulary. Head/tail selection retains at most 256 tokens including special tokens. The live/evaluation collator pads to a multiple of eight when needed; mask 1 denotes a retained position and 0 padding. Explicit role tags are not inserted.

12. Why can the best F1 checkpoint differ from minimum validation loss?
Cross-entropy depends on the assigned score of the reference class, while macro-F1 depends on discrete predictions and per-class precision/recall. Their optima need not coincide. Our rule selects development macro-F1 consistently, not whichever metric looks best on test.

13. How did you handle class imbalance?
B training counts are 6,434 legitimate, 4,685 suspicious and 4,935 scam; the reference test is balanced. B uses unweighted cross-entropy. We report macro and per-class metrics; that reporting choice does not rebalance training. Class-weighting would need a separate controlled experiment.

14. Why is binary ROC-AUC high while three-class macro-F1 is lower?
The binary ranking task merges suspicious and scam, so it does not require separating those two classes. ROC/AP assess score ordering across thresholds; primary binary predictions merge three-class argmax labels. Neither result establishes score calibration or deployment reliability.

15. What exactly does your latency measurement include?
Preprocessing, device transfer, forward pass and score conversion, with explicit CUDA synchronization if used. It excludes model initialization and UI/JSON display. Per input, two warmups precede ten measured batch-1 requests. Model/device and median/p95 are recorded; inference peak memory is not training peak memory.
''')
 shutil.copy2(RUNS/'model_B_diagnostics/comparison_replay.html',OUT/'conversation_comparison.html')
 # Extend the current detailed report with the actual rubric evidence.
 doc=Document(RUNS/'submission/ScamBench_KK_report.docx')
 for paragraph in doc.paragraphs:
  if paragraph.text.startswith('Updated 26 November 2026'):
   paragraph.text=paragraph.text.replace('Updated 26 November 2026',f'Updated {UPDATED}')
 doc.add_page_break();doc.add_heading(f'Defense evidence update — {UPDATED}',1)
 doc.add_paragraph('Intended users are researchers and students studying cross-lingual conversation-risk classification. Outputs support inspection; they do not verify identities or execute requests. False positives can interrupt benign security education, while false negatives miss malicious requests. Independent review, calibration and consequence evaluation remain necessary before deployment.')
 doc.add_paragraph('Source usage: the upstream shaw/scambench-training dataset card declares CC BY-SA 4.0 (checked 27 November 2026). Preserve attribution and applicable license notices. Our changes include risk-label derivation, Kazakh reference rows, family-aware partitions, silver data and screened expansion. Pretrained model weights are separate external dependencies. Source: https://huggingface.co/datasets/shaw/scambench-training .')
 doc.add_heading('Learning curves and checkpoint rule',2)
 doc.add_paragraph('702 logged training-loss averages, seven epoch evaluations and a final restored-best evaluation are retained. The training curve uses optional ten-record backward-looking smoothing; raw points remain visible. The restored-model evaluation is separate from the epoch curve. Training loss and full-development loss have different sample distributions. Checkpoint-2508 maximizes development macro-F1; later epochs do not improve it.')
 for name in ['B_training_validation_loss.png','B_validation_macro_f1.png']:
  doc.add_picture(str(EVIDENCE/name),width=DocInches(6.2))
 doc.add_heading('Classification and ranking metrics',2)
 t=doc.add_table(rows=1,cols=7);t.style='Light Shading Accent 1'
 for c,v in zip(t.rows[0].cells,['Model','Split','n','Acc','Macro P','Macro R','Macro F1']):c.text=v
 for r in metrics:
  for c,v in zip(t.add_row().cells,[r['model'],r['split'],r['test_n']]+[f"{float(r[k]):.4f}" for k in ['accuracy','macro_precision','macro_recall','macro_f1']]):c.text=v
 doc.add_paragraph('Class-wise precision/recall/F1/support are exported in defense_evidence/per_class_metrics.csv. The confusion matrix is shown below; each reference row has 100 cases.')
 doc.add_picture(str(EVIDENCE/'B_KK_confusion_matrix.png'),width=DocInches(5.5))
 doc.add_paragraph('Binary ranking metrics use aggregate normalized attack score p(SUSPICIOUS)+p(SCAM), positive label ATTACK. ROC-AUC: EN 0.99465, KK 0.9724. Average precision: EN 0.99750, KK 0.98288. AP is the stepwise average_precision_score convention, not trapezoidal PR area. These exploratory ranking results do not calibrate the scores or replace primary binary labels, which merge three-class argmax outputs. No test operating threshold was selected.')
 doc.add_heading('Training and inference efficiency',2)
 doc.add_paragraph('B logged training runtime is 18,277.7224 seconds, approximately 5 h 5 min, excluding separate final test evaluation. The reference architecture count is 278,045,955 parameters. GTX 1650 Ti capacity is about 4 GB; capacity is not measured peak use. Training peak GPU memory was not recorded.')
 if gpu:
  doc.add_paragraph('Windows inference measurements were received from the existing benchmark script, rather than the prepared notebook. Model weight fingerprint, data manifest, checkpoint, input fingerprints and padding/mask summaries match B. These are reported synchronized CUDA FP32 batch-1 measurements with two excluded warmups and ten requests per case. Timing includes preprocessing, transfer, forward and score conversion, and excludes model setup and display. Raw timing samples and the executed-script hash were not supplied; local validation checks identity, scope and summary consistency rather than recomputing quantiles or rerunning CUDA.')
  t=doc.add_table(rows=1,cols=6);t.style='Light Shading Accent 1'
  for c,v in zip(t.rows[0].cells,['Case','Tokens','Median ms','p95 ms','Allocated MiB','Reserved MiB']):c.text=v
  for r in gpu_check['measurements']:
   for c,v in zip(t.add_row().cells,[r['case'],str(r['used_tokens']),f"{r['median_ms']:.2f}",f"{r['p95_ms']:.2f}",f"{r['allocated_MiB']:.2f}",f"{r['reserved_MiB']:.0f}"]):c.text=v
  doc.add_paragraph('Recorded model setup is 15.06 seconds and is excluded from the warmed timing. Inference allocation ranges from 1,070.43 to 1,077.12 MiB; allocator reservation ranges from 1,118 to 1,122 MiB. These values include the loaded model, are not total-process GPU use, and do not estimate training peak memory. Ten requests per case provide an illustrative small benchmark, not a production latency guarantee. An unseen instructor example remains a separate live demonstration.')
 else:doc.add_paragraph('B GPU inference timing/memory are pending the Windows export; no values are estimated.')
 doc.add_paragraph('Local measured TF-IDF CPU benchmark: '+ '; '.join(r['case']+f" median {r['median_ms']:.3f} ms, p95 {r['p95_ms']:.3f} ms" for r in efficiency['measurements'])+'. These measurements are device/model-specific, include preprocessing and score conversion, and exclude model setup and display. They are not B GPU measurements.')
 doc.add_heading('Reproducible setup and live demonstration',2)
 doc.add_paragraph('Use reports/REPRODUCIBILITY.txt and requirements/ for setup, data, training, evaluation and checkpoint loading. Existing B users keep their working CUDA environment. The live notebook accepts instructor input, shows tokenizer IDs/mask/truncation and uncalibrated scores, and exports installed package versions without package URLs. CPU fallback uses the explicitly named expanded word TF-IDF baseline. A fresh Git checkout does not automatically include ignored datasets or weights; obtain the documented model/data artifacts.')
 doc.save(OUT/'ScamBench_KK_report.docx')
 # Current standalone research report supersedes the earlier appended report.
 current=ROOT/'docs/ScamBench_KK_Project_Report.docx'
 if current.exists():shutil.copy2(current,OUT/'ScamBench_KK_report.docx')
 technical=ROOT/'docs/ScamBench_KK_Technical_Documentation.docx'
 if technical.exists():shutil.copy2(technical,OUT/technical.name)
 coverage=f'''GUIDELINE COVERAGE — {UPDATED}

13 main slides: budgets sum to 600 s, including live demo. Five backup slides.
Exact spoken duration must be rehearsed; the script does not guarantee human timing.
Problem/input/outputs/intended users: slides 1–3 and dataset/model card.
Source/labels/distribution/splits/cleaning/tokenization: slides 2–3 and card.
Architecture/head/loss/parameters/fine-tuning: slides 4–5; full study guide.
Optimizer/LR/batch/epochs/schedule/regularization/seed: slide 6 and run/runner.
Loss and validation curves: slides 7–8; static PNG/PDF and source CSV included.
Held-out accuracy, macro P/R/F1, baseline, class-wise results: slide 9 and evidence CSVs.
Confusion/errors/limits: slides 10–11; replay and class-wise table.
ROC-AUC/AP for score-based binary ranking: backup; definition and positive class explicit.
Runtime/device/resource limits: slide 6 and efficiency backup; training peak is NOT MEASURED.
Live unseen/instructor input: local browser UI; notebook and CLI retained. CPU browser checks passed; CUDA UI rehearsal pending.
B GPU live demo and efficiency: Windows notebook prepared; execution/export still pending.
Dependency versions and train/eval/inference instructions: requirements/ and docs.
Report/dataset card/ethics/licensing/source attribution: report update and technical docs.
Repository visibility/link sharing: NOT VERIFIED / NOT SHARED by assistant.
Individual preparation: full study guide and Q&A; every member covers all pipeline stages.
Historical-test reuse is disclosed; a fresh independent confirmatory holdout is NOT AVAILABLE.
No new architecture superiority claim or test-guided threshold search was introduced.
'''
 if gpu:coverage=coverage.replace('B GPU live demo and efficiency: Windows notebook prepared; execution/export still pending.',
    'B GPU benchmark: reported Windows measurements received; identity/input/scope checks passed.\nUnseen instructor-input demo rehearsal is separate and remains a manual check.\nRaw timing samples absent; quantile arithmetic not independently recomputed. Training peak remains unmeasured.')
 (OUT/'GUIDELINE_COVERAGE.txt').write_text(coverage)
 with zipfile.ZipFile(OUT/'defense_10min_pack.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(OUT.iterdir()):
   if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
  for p in sorted(EVIDENCE.iterdir()):
   if p.is_file():z.write(p,'evidence/'+p.name)
  z.write(RUNS/'live_demo/efficiency_tfidf_local.json','evidence/efficiency_tfidf_local.json')
  if gpu:
   for name in ['efficiency_B_windows.json','B_measurement_verification.json','B_inference_efficiency.csv']:
    z.write(RUNS/'live_demo'/name,'evidence/'+name)
  for p in (ROOT/'requirements').iterdir():
   if p.is_file():z.write(p,'requirements/'+p.name)
  z.write(ROOT/'data/live_defense_bundle.zip','live_defense_bundle.zip')
  z.write(ROOT/'data/live_defense_cpu.zip','live_defense_cpu.zip')
  if (ROOT/'data/ui_demo_bundle.zip').exists():z.write(ROOT/'data/ui_demo_bundle.zip','ui_demo_bundle.zip')
 print('Built:',OUT,'main seconds:',clock,'main slides:',sum(not r['appendix'] for r in script),'total slides:',len(script),
       'main speech words:',sum(len(r['speech'].split()) for r in script if not r['appendix']))


if __name__=='__main__':main()
