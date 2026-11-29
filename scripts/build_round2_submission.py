"""Build a current, slide-aligned defense from verified A/B and replay artifacts.

Keeps the 23-November historical submission unchanged.
"""
import csv
import json
import pathlib
import zipfile
from docx import Document
from docx.shared import Pt as DocPt
from build_detailed_presentation import Deck,TEAL,BLUE
from train_transformer import write

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/round2_2026-11-24'
OUT=RUNS/'submission'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
 OUT.mkdir(exist_ok=True)
 a=load(RUNS/'xlmr_A_verified/verified_metrics.json');b=load(RUNS/'xlmr_B_verified/verified_metrics.json')
 tf=load(RUNS/'risk_tfidf/baselines.json')['word_mixed'];expanded=load(RUNS/'risk_tfidf_expanded/baselines.json')['word_mixed']
 blend=load(RUNS/'ensemble/test_metrics.json');selection=load(RUNS/'ensemble/selection.json')
 comparison=load(RUNS/'xlmr_B_verified/round2_B_comparison.json')
 diagnostics=load(RUNS/'model_B_diagnostics/verification.json')
 case_comparison=list(csv.DictReader((RUNS/'model_B_diagnostics/comparison.csv').open()))
 caseindex={r['id']:r for r in case_comparison}
 raw=load(ROOT/'data/imports/round2_B_diagnostics_results/round2_B_conversation_results.json');byid={r['id']:r for r in raw['results']}
 assert diagnostics['cases']==27 and diagnostics['counts']['model_B']['author_risk_matches']==17
 D=Deck();script=[]
 def S(title,subtitle,speech,cue='',appendix=False):
  n=len(script)+1
  script.append(dict(slide=n,title=title,speech=speech,cue=cue,appendix=appendix))
  return D.slide(title,subtitle,'SAY:\n'+speech+'\n\nON SCREEN:\n'+cue,
     source='Verified local artifacts | 26 November 2026',appendix=appendix)
 def table(s,h,r,widths=None,size=17):return D.table(s,h,r,widths=widths,size=size)
 def conclusion(s,t):D.takeaway(s,t)
 s=S('Kazakh risk detection: what changed with more data','Updated defense • models, controlled follow-ups and frozen conversation diagnostics',
  'Good afternoon. Our project studies risk detection and source-action prediction in Kazakh conversations. The latest result is that data expansion improved XLM-R’s Kazakh three-class macro-F1 from 0.637 to 0.717. Its strict SCAM recall also rose from 23 to 43 percent. However, binary detection and conversation reliability do not improve uniformly. I will explain the experiments and the evidence behind those conclusions.', 'Point to the three headline cards.')
 D.card(s,'0.7175','Kazakh 3-class macro-F1\nExpanded-data XLM-R B',.65,2.4)
 D.card(s,'0.7051','Matched expanded-data\nword TF-IDF baseline',4.8,2.4)
 D.card(s,'43 / 100','Reference SCAM cases\nidentified as SCAM by B',8.95,2.4)
 conclusion(s,'Data expansion helped these XLM-R runs; a Kazakh win over matched TF-IDF is not established.')
 s=S('From the earlier foundation to the current result','Dataset work → model comparisons → clean run A → expansion run B → diagnostics',
  'The earlier stage created the Kazakh extension, silver translations and family-based splits. We then implemented action prediction, MLP and conditional diffusion, and completed the original XLM-R run. Round two cleaned duplicate overlap, tested a larger training budget in A, and added new English and Kazakh pairs in B. We now compare frozen conversation behavior as well as benchmark scores.', 'Follow the timeline from left to right.')
 D.flow(s,[('Foundation','Reference pairs and labels\nFamily-aware partitions'),('A: clean training','14,752 training examples\nUp to 8 epochs'),('B: expansion','16,054 training examples\nSame listed settings')])
 conclusion(s,'The phases answer different questions; keep their data conditions explicit.')
 s=S('One conversation, two supervised targets','Conversation contents are inputs; annotations and recorded actions are targets.',
  'Risk prediction assigns LEGITIMATE, SUSPICIOUS or SCAM. Binary reporting merges the last two classes as ATTACK. Action prediction assigns a source category such as engage, verify, refuse or audit. It predicts the recorded decision; it does not execute it or learn through interactive rewards. Our latest A and B transformer runs evaluate risk only.', 'Trace the input and the two output categories.')
 D.flow(s,[('Conversation','Contents in message order\nNo target metadata'),('Risk','LEGITIMATE\nSUSPICIOUS / SCAM'),('Action','Engage, verify, refuse\nAudit and other categories')])
 conclusion(s,'Action scores measure source-label agreement, not safe execution.')
 s=S('Silver data: machine translation with inherited labels','Automatically created supervision; native-speaker semantic review is incomplete.',
  'Silver data is machine-translated Kazakh text carrying the original English risk and action labels. It gives the model additional Kazakh exposure, but inherited labels and translation errors can affect quality. Earlier, mixed training raised the word baseline’s Kazakh macro-F1 from 0.409 to 0.667. The new expansion adds 651 further English and Kazakh pairs after automatic checks.', 'Follow English text through translation to the silver training examples.')
 D.flow(s,[('English source','Existing risk and action\nannotations'),('Translation + checks','Chunk long messages\nPreserve protected literals'),('Kazakh silver','Inherit source labels\nHuman review pending')])
 conclusion(s,'Automatic checks detect some failures; they cannot establish semantic correctness.')
 s=S('Comparison protocol: fixed development and test files','Families stay separated; development chooses checkpoints and settings.',
  'We removed training families whose full text overlapped development or test after whitespace normalization. The original clean training set has 14,752 rows. B adds 651 paired sources and translations, reaching 16,054 rows. Development and the 300 English/Kazakh test pairs remain byte-for-byte unchanged. This supports paired comparisons, but the historical test has already influenced project development.', 'Read the A and B training counts, then the fixed held-out counts.')
 table(s,['Partition','A: clean','B: expanded'],[['English training',11173,11824],['Silver Kazakh training',3579,4230],['Development EN + KK','1,208 + 399','unchanged'],['Paired test EN / KK','300 / 300','unchanged']],widths=[6.1,3,3])
 conclusion(s,'Same listed A/B hyperparameters and library versions; added data changes update counts and schedule.')
 s=S('Metrics: three-class and binary scores answer different questions','Macro-F1 averages per-class F1 values; it is not accuracy.',
  'Macro-F1 combines precision and recall separately for each class, then weights those class scores equally. Strict risk classification separates all three labels. Binary reporting only separates legitimate conversations from the merged attack category. For actions, only five of thirteen categories appear in this test. We therefore state the label set and averaging convention whenever we present a result.', 'Compare the three metric cards.')
 D.card(s,'3-class risk','Normal versus suspicious\nversus scam',.65,2.4)
 D.card(s,'Merged binary','LEGITIMATE versus ATTACK\nSCAM + SUSPICIOUS',4.8,2.4)
 D.card(s,'Supported actions','5 evaluated categories\n13-category output schema',8.95,2.4)
 conclusion(s,'Always inspect strict SCAM recall and false alarms alongside aggregate F1.')
 s=S('Model families: what each representation learns','Simple lexical models, neural heads, frozen semantics and end-to-end adaptation.',
  'TF-IDF counts weighted words and phrases, and a linear SVM learns class boundaries. The MLP learns nonlinear relationships from compressed features. Frozen LaBSE provides multilingual semantic embeddings without updating its encoder. XLM-R updates a contextual transformer encoder and its risk head. We compare MLP and diffusion with matched features to avoid attributing every gain to architecture.', 'Read from representation to prediction head.')
 table(s,['Representation','Head / learning','Main property'],[['Word TF-IDF','Linear SVM','Full flattened text; surface cues'],['Word128 / Hybrid512','MLP and diffusion','Matched dense-head comparison'],['LaBSE768 + 54 measurements','Encoder frozen; heads trained','Multilingual semantic features'],['XLM-R tokens','Encoder and head fine-tuned','Contextual, 256-token head/tail']],widths=[4,4,4.1],size=16)
 conclusion(s,'Different model families also differ in input coverage and training cost.')
 s=S('Diffusion training: remove noise from a label residual','CARD-inspired label classification, conditioned on text and a frozen MLP.',
  'First we train an MLP guidance classifier and freeze it. We represent the reference class as a one-hot vector, subtract the guidance distribution and add Gaussian noise. A denoiser receives that noisy residual, text features, guidance and a timestep. It learns to predict the added noise. This is a label-generation adaptation inspired by CARD.', 'Trace residual → corruption → noise predictor.')
 D.flow(s,[('Clean residual','One-hot label y\nminus guidance p(x)'),('Forward corruption','Random timestep\nAdd Gaussian noise'),('Denoising network','Condition on x, p(x), t\nPredict noise')])
 conclusion(s,'A small noise-prediction loss does not by itself establish better classification.')
 s=S('Diffusion inference and the observed result','Random noise → reverse denoising → repeated label samples → class votes.',
  'Inference starts from random noise without a reference label. We use 100 reverse steps and eight samples conditioned on the same text and guidance. The votes are not established as calibrated confidence. Initially, diffusion scored 0.513 risk macro-F1 against the matched MLP’s 0.547. Richer lexical features improved both point estimates, but did not establish a reliable diffusion-head advantage.', 'Follow the three stages, then compare the MLP and diffusion scores.')
 D.flow(s,[('Random residual','No gold label at inference\nText conditions stay fixed'),('Reverse process','100 denoising steps\n8 label samples'),('Observed KK risk','Word128: MLP .547 / diff .513\nHybrid: MLP .590 / diff .573')])
 conclusion(s,'The implementation is complete; the tested diffusion head is not our strongest model.')
 s=S('A and B: the same memory-conscious training recipe','4 GB GTX 1650 Ti • physical batch 1 • effective batch 32 • Adafactor',
  'Both round-two runs use XLM-R base, 256-token head-and-tail inputs, physical batch one, accumulation 32 and Adafactor. They permit up to eight epochs and stop after two non-improving epoch evaluations. A selects about epoch four; B selects about epoch five. More data changes the number of optimizer updates and the budget-based schedule, so we do not isolate translation alone as the cause.', 'Compare A and B budgets, selection and packages.')
 table(s,['Setting','A','B'],[['Maximum epochs',8,8],['Selected epoch / update','4 / 1,844','≈5 / 2,508'],['Stopping epoch','6','≈7'],['Best development macro-F1','0.9190','0.9269'],['PyTorch / Transformers','2.5.1 / 4.46.3','same']],widths=[6.1,3,3])
 conclusion(s,'Checkpoint choice uses development scores; test scores do not choose the epoch.')
 s=S('Expansion quality funnel: 953 candidates → 651 pairs','Heuristic similarity filtering, translation checks and duplicate exclusions.',
  'We audited 953 unused English families. Automatic similarity and text checks retained 771. Translation processed or reused 5,379 distinct messages, preserving protected literals and chunking long text. Translation checks retained 654 conversations, and duplicate filtering removed another three. We added the remaining 651 English/Kazakh pairs. Semantic and label review remain pending.', 'Follow the funnel and state what each filter can and cannot establish.')
 D.flow(s,[('953 → 771','Candidate similarity\nand text/target screens'),('771 → 654','Automatic translation\nchecks; 117 quarantined'),('654 → 651','Exclude 3 duplicate\ntranslated texts')])
 conclusion(s,'651 new families, 1,302 added training rows; automatic pass is not human validation.')
 s=S('B training: best development score near epoch five','Epochs six and seven did not exceed the selected checkpoint.',
  'B reaches its best development macro-F1, 0.9269, near epoch five. The next two epoch evaluations do not improve it, so early stopping ends the run near epoch seven and restores checkpoint-2508. The final repeated evaluation uses the selected weights; it is not another training epoch. Now we can inspect the held-out comparisons.', 'Point to epoch five and the two subsequent evaluations.')
 D.chart(s,[str(i+1) for i in range(len(comparison['evaluations']))],[('B development macro-F1',[r['eval_macro_f1'] for r in comparison['evaluations']])])
 conclusion(s,'A high development score must be reported separately from reference-test performance.')
 models=[('XLM-R A',a),('XLM-R B',b),('TF-IDF clean',tf),('TF-IDF expanded',expanded)]
 s=S('Three-class results: expansion helps both model families','Matched expanded-data baselines matter when interpreting the transformer result.',
  'On Kazakh, XLM-R rises from 0.637 in A to 0.717 in B. Expanded word TF-IDF also improves, from 0.667 to 0.705. On English, B reaches 0.769. The gain over A is supported by paired family resampling. B’s Kazakh lead over the matched expanded TF-IDF baseline is smaller and its interval includes zero. We should distinguish those two comparisons.', 'Compare A/B first, then clean/expanded TF-IDF.')
 D.chart(s,[n for n,_ in models],[('English',[m['test_en']['macro_f1'] for _,m in models]),('Kazakh',[m['test_kk']['macro_f1'] for _,m in models])])
 conclusion(s,'B is higher in point estimate on Kazakh; superiority over expanded TF-IDF is not established.')
 s=S('Stronger class separation, weaker binary point estimate','Kazakh reference test; the same 300 cases for every row.',
  'B improves three-class separation but its binary macro-F1 declines slightly from 0.912 in A to 0.905. Expanded TF-IDF reaches 0.912. Binary attacks missed as legitimate increase from 16 in A to 19 in B, while legitimate false alarms fall from eight to seven. This is why we retain multiple metrics instead of declaring one model best for every use.', 'Read the three-class and binary columns separately.')
 table(s,['Model','3-class macro-F1','Binary macro-F1'],[[n,f"{m['test_kk']['macro_f1']:.4f}",f"{m['test_kk']['binary_macro_f1']:.4f}"] for n,m in models],widths=[6.1,3,3])
 conclusion(s,'Improved SCAM/SUSPICIOUS separation does not guarantee fewer attacks missed altogether.')
 s=S('What changed in the Kazakh SCAM row?','100 reference SCAM conversations; columns are predicted classes.',
  'A predicts 23 of the 100 SCAM cases as SCAM, 69 as SUSPICIOUS and eight as LEGITIMATE. B predicts 43 as SCAM, 47 as SUSPICIOUS and ten as LEGITIMATE. The strict recognition gain is substantial, while two additional SCAM examples become legitimate predictions. These counts make the benefit and the remaining failure visible.', 'Compare SCAM gains and LEGITIMATE misses in the two rows.')
 table(s,['Reference: SCAM','Predicted LEGITIMATE','Predicted SUSPICIOUS','Predicted SCAM'],[['A',8,69,23],['B',10,47,43]],widths=[3.1,3,3,3],size=18)
 conclusion(s,'SCAM recall: 23% → 43%; B still misses or downgrades 57 of 100 strict SCAM labels.')
 s=S('Uncertainty: which improvements are supported?','2,000 paired-family bootstrap rounds; preserve related-example dependence.',
  'The Kazakh three-class interval for B minus A is approximately plus 0.035 to plus 0.127, supporting an improvement for these runs on this historical test. Against expanded TF-IDF, the interval runs from minus 0.049 to plus 0.077. The English three-class comparison against expanded TF-IDF is positive. These remain single-seed exploratory findings rather than universal architecture rankings.', 'Check whether each interval crosses zero.')
 ci=comparison['comparisons']
 entries=[('KK: B − A','test_kk/XLM-R A/three_class'),('KK: B − expanded TF-IDF','test_kk/Expanded word TF-IDF/three_class'),('EN: B − expanded TF-IDF','test_en/Expanded word TF-IDF/three_class')]
 table(s,['Three-class contrast','95% family-bootstrap interval'],[[label,f"[{ci[key]['ci95'][0]:+.4f}, {ci[key]['ci95'][1]:+.4f}]"] for label,key in entries],widths=[7.1,5])
 conclusion(s,'Positive evidence for B versus A; uncertainty remains for Kazakh B versus matched TF-IDF.')
 s=S('The A-model blend: a completed negative/mixed follow-up','Weight selected on silver-Kazakh development data before test evaluation.',
  'We also combined the clean TF-IDF model with XLM-R A. Development selected 70 percent TF-IDF and 30 percent XLM-R. The blend reached 0.645 three-class and 0.919 binary macro-F1 on Kazakh. The binary point estimate is higher, but all paired comparison intervals include zero. This blend uses A, not B, and is not evidence for a reliable ensemble improvement.', 'Keep the A-blend label distinct from the current B model.')
 table(s,['Kazakh risk model','3-class macro-F1','Binary macro-F1'],[['Clean TF-IDF','0.6675','0.8983'],['XLM-R A','0.6367','0.9117'],['70/30 A blend',f"{blend['test_kk']['blend']['macro_f1']:.4f}",f"{blend['test_kk']['blend']['binary_macro_f1']:.4f}"]],widths=[6.1,3,3])
 conclusion(s,'Softmax-normalized margins/logits are not calibrated probabilities; no test-weight search followed.')
 s=S('Behavioral validation: replay the exact same 27 cases','Original word model, original XLM-R replay and expanded-data B.',
  'We replayed the unchanged 27 authored conversations using model B, predicting after every available prefix. Case hashes match, all four exported score partitions align, and the exported scores reproduce all 600 saved B benchmark labels. The earlier replay is the original three-epoch-budget XLM-R, not round-two A. The authored expectations are not independently validated labels.', 'Distinguish benchmark consistency checks from the authored conversation cases.')
 D.card(s,'Verified identity','Frozen case-file hash\nModel/export metadata\n600 saved test labels',.65,2.4)
 D.card(s,'Prefix replay','Only messages available\nat the current turn\nRisk predictions only',4.8,2.4)
 D.card(s,'Diagnostic scope','27 dependent cases\nDraft Kazakh wording\nNo new accuracy benchmark',8.95,2.4)
 conclusion(s,'These checks establish output consistency, not independent annotation correctness or deployment safety.')
 s=S('B fixes some cases and regresses on others','Compare author-intended final risk with the original XLM-R replay.',
  'B corrects the English self-service reset and quoted-injection lesson. It also regresses on the English gradual-escalation example and its long variant. Benign awareness posters remain false positives. The final risk match count is unchanged at 17 of 27, although which cases match has changed. All examples are retained, including failures.', 'Show one corrected benign case and one regressed attack.')
 names=['self_service_reset_en','quoted_injection_lesson_en','gradual_escalation_en','gradual_escalation_en_long','security_awareness_poster_kk']
 table(s,['Authored case','Intended','Original XLM-R','B'],[[n,caseindex[n]['authored_risk'],caseindex[n]['original_xlmr'],caseindex[n]['model_B']] for n in names],widths=[5.8,2.1,2.1,2.1],size=15)
 conclusion(s,'Benchmark gains coexist with unresolved and newly visible diagnostic failures.')
 s=S('Late escalation: Kazakh succeeds, English fails','Same intended attack scenario, different language realizations.',
  'For the gradual Kazakh escalation, B stays legitimate through benign context and flags the final malicious request as SCAM. The English version remains LEGITIMATE at every turn, including the final request. This language contrast deserves investigation. It does not prove a single internal cause, and we should not rewrite the frozen case to manufacture a success.', 'Point to the fifth-turn difference; open the comparison HTML for full messages.')
 table(s,['Turn','English B risk','Kazakh B risk'],[[i+1,byid['gradual_escalation_en']['timeline'][i]['risk'],byid['gradual_escalation_kk']['timeline'][i]['risk']] for i in range(5)],widths=[2.1,5,5],size=18)
 conclusion(s,'Earlier benign prefixes lack future evidence; do not grade them using final-case expectations.')
 s=S('Diagnostic counts: unchanged strict matches, one binary gain','Counts describe author-intended scenarios, not population performance.',
  'B matches 17 authored final risk labels, the same number as the original XLM-R replay. Its binary count rises from 21 to 22. The original word model matches 14 risk labels and 20 binary labels. These language pairs and variants are dependent, and no independent adjudication has established their expectations. The useful finding is the specific behavior change, not a new benchmark score.', 'Read the counts as diagnostics and refer back to the concrete cases.')
 table(s,['Frozen replay model','Author risk matches','Author binary matches'],[[n.replace('_',' '),str(v['author_risk_matches'])+'/27',str(v['author_binary_matches'])+'/27'] for n,v in diagnostics['counts'].items()],widths=[6.1,3,3])
 conclusion(s,'No claim that the overall conversation reliability problem is solved.')
 s=S('Remaining limitations: data, context and evaluation scope','Known constraints should guide the next experiments.',
  'Risk labels inherit source policy decisions, and native-speaker translation review remains incomplete. The historical benchmark has influenced development. The transformer sees 256 head-and-tail tokens, truncating 185 Kazakh test inputs, but truncation has not been proven to cause the errors. Most architecture results use one seed. Action evaluation covers only five categories. These limits remain despite the improved benchmark.', 'Connect each limitation to a measurable future check.')
 table(s,['Limitation','Required evidence'],[['Inherited labels / machine translation','Independent review; record uncertain cases'],['Reused benchmark / one seed','Fresh family-safe evaluation and fixed-seed replication'],['Limited context / false alarms','Controlled context tests; benign security diagnostics'],['Five supported actions','Broader reviewed action coverage']],widths=[5.4,6.7],size=16)
 conclusion(s,'A benchmark gain is evidence for this experiment, not proof of safe deployment.')
 s=S('Next work: freeze findings, review data, confirm generalization','Prioritize new evidence over another unstructured search.',
  'We should now preserve B and the sparse baselines, complete blinded review, and evaluate fixed choices on fresh reviewed conversations. A replication seed would help distinguish a stable gain from run variability. Context-length experiments should keep other settings fixed. We should report benign false alarms, attack misses and inference cost. Additional test-guided tweaks would weaken the evidence rather than confirm it.', 'Follow the order: review → fresh evaluation → controlled replication.')
 D.flow(s,[('Review','Labels and translations\nIndependent judgments'),('Confirm','Fresh family-safe cases\nFrozen settings / more seeds'),('Target failures','Late English attacks\nBenign security false alarms')])
 conclusion(s,'Keep the old 27-case challenge unchanged as a regression suite.')
 s=S('What we can defend now','Implemented methods, verified comparisons and explicit behavioral limits.',
  'Our latest evidence supports three conclusions. Expansion improved XLM-R’s three-class results compared with A, and the matched sparse baseline improved too. XLM-R B does not establish a Kazakh advantage over expanded TF-IDF, and binary scores involve a trade-off. Finally, frozen conversation replay reveals both fixes and regressions despite the benchmark gain. This gives us a reproducible result and a clear plan for independent confirmation. Thank you.', 'Close with these three findings; keep the following slides for questions.')
 D.card(s,'Data helps','A → B Kazakh macro-F1\n0.6367 → 0.7175',.65,2.4)
 D.card(s,'Controls matter','Expanded TF-IDF: 0.7051\nNo established KK B lead',4.8,2.4)
 D.card(s,'Failures remain','Strict matches: 17 / 27\nEnglish attack missed\nBenign posters flagged',8.95,2.4)
 conclusion(s,'Reproducible progress with a bounded claim and preserved negative results.')
 # Backup material: historical CPU architectures and reporting conventions.
 s=S('Historical CPU comparisons: risk and action','Appendix • seed-42 Kazakh point estimates on the earlier fixed protocol.',
  'These are the earlier matched CPU comparisons. Richer features improve some point estimates, but diffusion does not establish an advantage over its matched MLP. Action scores average five supported categories, not thirteen. The semantic heads also have a three-seed stability check in the archived full report.', 'Use when asked how the diffusion and action experiments performed.',True)
 table(s,['Model / features','Risk macro-F1','Supported-action F1'],[['Word128 MLP','.5466','.3850'],['Word128 diffusion','.5131','.3640'],['Hybrid512 MLP','.5898','.3798'],['Hybrid512 diffusion','.5735','.3872'],['LaBSE + measurements MLP','.5806','.4104'],['LaBSE + measurements diffusion','.5756','.4033'],['Development-selected sparse','.6683','.4328']],widths=[6.1,3,3],size=16)
 s=S('B confusion matrix: complete Kazakh test','Appendix • reference rows and predicted columns; 100 cases per row.',
  'The full matrix shows both kinds of error. B has seven false alarms among legitimate conversations and nineteen merged attacks predicted legitimate. Many strict SCAM errors become SUSPICIOUS. The output labels inherit the source taxonomy, whose independent quality review remains pending.', 'Read rows as references, columns as predictions.',True)
 table(s,['Reference ↓ / prediction →','LEGITIMATE','SUSPICIOUS','SCAM'],[['LEGITIMATE',93,0,7],['SUSPICIOUS',9,84,7],['SCAM',10,47,43]],widths=[4.1,2.65,2.7,2.65],size=19)
 s=S('Reproducibility: what was checked','Appendix • metadata and prediction consistency; model weights remain on Windows.',
  'We verified source manifests, fixed held-out files, class mappings and recomputed metrics. The returned B logits reproduce all 600 saved labels, and replay logits agree with their displayed risks. We did not load B weights locally. The early-stopping and checkpoint metadata are internally consistent. This separates output verification from annotation validation.', 'Use the artifact paths for reproducibility questions.',True)
 table(s,['Artifact','Evidence'],[['xlmr_B_verified/','Metrics, checkpoint selection and paired intervals'],['model_B_diagnostics/comparison_replay.html','All 27 cases; original word / original XLM-R / B'],['ensemble/','Frozen A-blend selection and evaluation'],['gpu_round2_expanded/manifest.json','Data hashes and expansion counts']],widths=[6.1,6],size=16)
 s=S('Sources and method provenance','Appendix • method references; our reported outcomes come from local artifacts.',
  'The dataset is the local processed ScamBench snapshot. Conditional diffusion is a CARD-inspired adaptation, not a reproduction of the paper’s benchmark scores. LaBSE is the frozen semantic encoder, and XLM-R base is the fine-tuned encoder. These sources establish method provenance; all project outcomes are computed from the saved local predictions.', 'Acknowledge methods without borrowing their benchmark claims.',True)
 refs=[('Source corpus','https://huggingface.co/datasets/shaw/scambench-training'),('CARD — Han et al., 2022','https://arxiv.org/abs/2206.07275'),('LaBSE — Feng et al., 2022','https://aclanthology.org/2022.acl-long.62/'),('XLM-R base model card','https://huggingface.co/FacebookAI/xlm-roberta-base')]
 table(s,['Source','Link'],refs,widths=[4.1,8],size=15)
 # Speech and PowerPoint notes are generated from the same records.
 speech='UPDATED SLIDE-ALIGNED DEFENSE — 26 November 2026\nSlides 1–24: main narrative, approximately 13–16 minutes with pauses.\nSlides 25–28: backup material. Read SAY; screen cues are not spoken.\n\n'
 for record in script:
  speech+=f"{'BACKUP' if record['appendix'] else 'SLIDE'} {record['slide']} — {record['title']}\n[On screen: {record['cue']}]\n\nSAY:\n{record['speech']}\n\n"
 (OUT/'defense_speech.txt').write_text(speech)
 (OUT/'presentation_speaker_notes.txt').write_text(speech)
 write(OUT/'slide_script.json',script)
 D.p.save(OUT/'ScamBench_KK_presentation.pptx')
 # Updated written report, distinct from the historical submission.
 doc=Document();doc.styles['Normal'].font.name='Calibri';doc.styles['Normal'].font.size=DocPt(11)
 doc.add_heading('ScamBench-KK: verified round-two results',0)
 doc.add_paragraph('Updated 26 November 2026. Author / course: [complete before submission].')
 doc.add_paragraph('The latest expansion experiment adds 651 English/Kazakh training pairs and raises XLM-R Kazakh three-class macro-F1 from 0.6367 to 0.7175. The matched expanded word baseline reaches 0.7051. The paired family-bootstrap interval supports B versus A, while B versus expanded TF-IDF remains uncertain on Kazakh. Binary performance and authored diagnostics show trade-offs.')
 doc.add_heading('Data and protocol',1)
 doc.add_paragraph('A uses 14,752 clean training rows; B uses 16,054. Development contains 1,208 English and 399 silver Kazakh rows; evaluation contains 300 English/Kazakh pairs from 273 families, balanced over three risk classes. Development/test bytes are unchanged. Duplicate-overlap cleaning excludes entire training families. Near-duplicate screening is heuristic, and historical test reuse limits confirmation.')
 doc.add_paragraph('Expansion starts with 953 unused English families; 771 pass automatic source checks. Processing/reuse of 5,379 unique message strings yields 654 automatically accepted translated conversations; three duplicate translated texts are excluded. The remaining 651 pairs retain source labels. Native-speaker semantic review and independent source-label review are pending.')
 doc.add_heading('Methods and selection',1)
 doc.add_paragraph('Word TF-IDF/SVM is the lexical reference. Historical CPU experiments compare MLP and CARD-inspired label diffusion with matched features, and add frozen LaBSE embeddings. Diffusion predicts label noise conditioned on text and a frozen MLP, then samples labels through reverse denoising. It is not text generation or interactive decision learning. Action prediction reports five supported categories within a thirteen-action schema.')
 doc.add_paragraph('A and B use XLM-R base, seed 42, 256-token head/tail input, batch 1, accumulation 32, Adafactor and a maximum eight epochs. Checkpoints are selected on pooled development macro-F1, with patience two epoch evaluations. B selects checkpoint-2508 near epoch five and stops near epoch seven. Package versions and listed hyperparameters match A; data expansion changes updates and the budget-based schedule.')
 doc.add_heading('Paired benchmark results',1)
 metrics=[]
 t=doc.add_table(rows=1,cols=5);t.style='Light Shading Accent 1'
 for c,v in zip(t.rows[0].cells,['Language','Model','3-class F1','Binary F1','SCAM recall']):c.text=v
 for lang in ['test_en','test_kk']:
  for name,m in models:
   row=dict(language=lang,model=name,macro_f1=m[lang]['macro_f1'],binary_macro_f1=m[lang]['binary_macro_f1'],scam_recall=m[lang]['per_class']['SCAM']['recall']);metrics.append(row)
   for c,v in zip(t.add_row().cells,[lang,name,f"{row['macro_f1']:.4f}",f"{row['binary_macro_f1']:.4f}",f"{row['scam_recall']:.2f}"]):c.text=v
 doc.add_paragraph('For Kazakh three-class macro-F1, B minus A is +0.0807 with 95% paired-family bootstrap interval [+0.0345, +0.1266]. B minus expanded TF-IDF is +0.0123 with interval [−0.0489, +0.0769]. English B versus expanded TF-IDF has interval [+0.0240, +0.1236]. These are exploratory single-seed comparisons on the historical benchmark, not population guarantees.')
 doc.add_paragraph('Kazakh SCAM recall rises from 23% to 43%. The B SCAM confusion row is 10 LEGITIMATE, 47 SUSPICIOUS, 43 SCAM. Binary attack misses rise from 16 to 19 of 200, while legitimate false alarms fall from eight to seven of 100. This explains why stricter class separation improves without a binary gain.')
 doc.add_heading('A-model score combination',1)
 doc.add_paragraph('A fixed eleven-weight search selects 70% clean TF-IDF and 30% XLM-R A using silver-Kazakh development macro-F1 and pooled tie-break. Test evaluation occurs after selection. Kazakh scores are 0.6451 three-class and 0.9191 binary macro-F1; all paired intervals against constituent models include zero. Softmax-normalized scores are not established as calibrated probabilities. This does not evaluate a B-model ensemble.')
 doc.add_heading('Frozen conversation diagnostics',1)
 doc.add_paragraph('The original 27 authored cases and per-turn prefixes are unchanged. All four B score partitions align and all 600 test argmax predictions reproduce saved B labels. Case hashes, weight fingerprint and selected-checkpoint metadata agree across exports. B weights remain on Windows, so this verifies score/prediction consistency rather than local weight replay.')
 doc.add_paragraph('The earlier replay comparator is the original three-epoch-budget XLM-R, not round-two A. B matches 17/27 author-intended final risk labels, unchanged from the original XLM-R; binary matches increase from 21 to 22. It fixes self_service_reset_en and quoted_injection_lesson_en, but regresses on gradual_escalation_en and its long variant. Kazakh gradual escalation is flagged at the final turn; English remains legitimate. Benign security-awareness posters remain flagged. Prefixes are inspected without grading against future final labels.')
 doc.add_paragraph('Authored expectations are not independently validated gold. Language pairs and variants are dependent; these counts are not benchmark accuracy estimates. No action fine-tuning or action execution is claimed for B.')
 doc.add_heading('Limitations and next work',1)
 doc.add_paragraph('Priorities are independent translation/label review, fresh family-safe confirmation, fixed-seed replication and controlled context tests. At 256 tokens, 185/300 Kazakh test inputs are truncated; this has not been established as the cause of errors. Keep frozen diagnostics unchanged, broaden action coverage and report false alarms, misses and inference cost. Avoid further test-driven tuning as evidence of confirmation.')
 doc.add_heading('References and reproducibility',1)
 for name,url in refs:doc.add_paragraph(name+': '+url)
 doc.add_paragraph('Reproducible builder: scripts/build_round2_submission.py. Benchmark verification: scripts/import_gpu_results.py and summarize_round2_B.py. Frozen-case verification: scripts/review_model_B_diagnostics.py. Full evidence remains in xlmr_B_verified/, ensemble/ and model_B_diagnostics/.')
 doc.save(OUT/'ScamBench_KK_report.docx')
 with (OUT/'all_risk_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
 for source,name in [(RUNS/'model_B_diagnostics/comparison_replay.html','conversation_comparison.html'),(RUNS/'xlmr_B_verified/RESULT_REVIEW.html','benchmark_result_review.html')]:shutil_copy(source,OUT/name)
 (OUT/'defense_questions.txt').write_text('''UPDATED DEFENSE QUESTIONS — 26 November 2026

1. What is the strongest new result?
XLM-R B improves Kazakh three-class macro-F1 from A's 0.6367 to 0.7175. The paired-family 95% interval for the difference is [+0.0345,+0.1266]. This supports a gain for these single-seed runs on the historical test.

2. Does B beat TF-IDF?
Expanded-data TF-IDF scores 0.7051. B is higher in point estimate, but the Kazakh interval includes zero, so a reliable lead is not established. The English three-class interval is positive.

3. Is the expanded data human-validated?
No. It passed automatic similarity, text, entity and translation checks. Native-speaker semantic review and independent label review are pending. We retained 651 new English/Kazakh pairs after filtering.

4. Why did binary performance decline?
B separates more SCAM cases from SUSPICIOUS, but merged attacks missed as legitimate rise from 16 to 19 of 200. Report the trade-off instead of substituting the higher three-class score for binary performance.

5. Did the conversation demo improve overall?
B matches 17 author-intended final risk labels, unchanged from the original XLM-R replay. Binary matches rise from 21 to 22. It fixes two benign English cases and regresses on two English escalation cases. These dependent authored diagnostics are not benchmark accuracy estimates.

6. Which XLM-R is the demo comparator?
The original three-epoch-budget model, not Round 2 A. A does not have a comparable frozen replay here. Benchmark A/B comparisons are separate.

7. What was verified?
Manifest/row/label alignment, metric recomputation, checkpoint/log consistency, frozen case identity, per-prefix logits and reproduction of all 600 saved B labels from returned scores. B weights remain on Windows; no local B weight replay was performed.

8. Why stop at epoch seven?
The best checkpoint was near epoch five. Two subsequent epoch evaluations did not improve development macro-F1, triggering early stopping and restoration of checkpoint-2508.

9. What did diffusion do?
It predicted noise in a label residual conditioned on text and a frozen MLP, then sampled labels through reverse denoising. This is a CARD-inspired classifier. The tested heads did not establish a matched MLP advantage.

10. What should happen next?
Independent review, fresh family-safe confirmation, fixed-seed replication and controlled context experiments. Preserve the old diagnostic cases and report false alarms, misses and runtime alongside F1.
''')
 with zipfile.ZipFile(OUT/'submission_pack.zip','w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(OUT.iterdir()):
   if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
  for folder in ['xlmr_B_verified','model_B_diagnostics']:
   for name in ['verification.json','round2_B_comparison.json','comparison.csv']:
    p=RUNS/folder/name
    if p.exists():z.write(p,'evidence/'+folder+'/'+name)
 print('Updated submission:',OUT,'slides:',len(D.p.slides),'main speech words:',sum(len(r['speech'].split()) for r in script if not r['appendix']))


def shutil_copy(a,b):b.write_bytes(a.read_bytes())


if __name__=='__main__':main()
