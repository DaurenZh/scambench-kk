"""Build separate project/report and technical manuals from verified local evidence.

The supplied Moderation Studio documents inform structure only. Their data,
models, claims, names and application features are not copied.
"""
import csv
import hashlib
import json
import pathlib
import subprocess
from datetime import datetime,timezone

from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/round2_2026-11-24'
OUT=ROOT/'docs'
DATE='29 November 2026'
REPO='https://github.com/DaurenZh/scambench-kk'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvrows(p):return list(csv.DictReader(p.open()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def architecture_figure():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.patches import FancyBboxPatch
 fig,ax=plt.subplots(figsize=(10,4.2));fig.patch.set_facecolor('white')
 ax.set(xlim=(0,10),ylim=(0,4.2));ax.axis('off')
 boxes=[(.15,2.5,'Conversation contents','Join in order with newlines'),(3.55,2.5,'Word TF-IDF + SVM','Whole conversation; sparse features'),(3.55,.5,'XLM-R + risk head','256 tokens; 12 encoder layers'),(7,1.5,'Three risk labels','Scores are uncalibrated')]
 for x,y,title,body in boxes:
  ax.add_patch(FancyBboxPatch((x,y),2.85,1.15,boxstyle='round,pad=.08',facecolor='#EDF5F6',edgecolor='#125F68',linewidth=1.4))
  ax.text(x+1.425,y+.77,title,ha='center',va='center',fontsize=11,weight='bold',color='#17354F')
  ax.text(x+1.425,y+.34,body,ha='center',va='center',fontsize=8,color='#334155')
 for start,end in [((3,3.07),(3.45,3.07)),((1.57,2.42),(3.45,1.07)),((6.5,3.07),(6.9,2.3)),((6.5,1.07),(6.9,1.85))]:
  ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',color='#125F68',lw=1.6))
 ax.text(.15,.05,'Alternative risk backends share the local UI, CLI and notebook inference engine.',fontsize=9,color='#334155')
 (OUT/'assets').mkdir(exist_ok=True)
 fig.savefig(OUT/'assets/architecture.png',dpi=200,bbox_inches='tight');plt.close(fig)


def document(kind,title,subtitle):
 d=Document();sec=d.sections[0];sec.page_width=Inches(8.27);sec.page_height=Inches(11.69)
 sec.top_margin=sec.bottom_margin=Inches(.7);sec.left_margin=sec.right_margin=Inches(.78)
 styles=d.styles
 for name in ['Normal','Body Text']:
  styles[name].font.name='Calibri';styles[name].font.size=Pt(11)
  styles[name].paragraph_format.space_after=Pt(7)
  styles[name].paragraph_format.line_spacing=1.12
 for name,size in [('Title',31),('Heading 1',20),('Heading 2',13)]:
  styles[name].font.name='Calibri';styles[name].font.size=Pt(size);styles[name].font.color.rgb=RGBColor.from_string('17354F')
 header=sec.header.paragraphs[0];header.text='SCAMBENCH–KK  /  '+kind.upper();header.style='Caption';header.runs[0].font.color.rgb=RGBColor.from_string('125F68')
 footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
 footer.add_run('ScamBench-KK · '+DATE+'  |  ')
 field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
 d.add_paragraph(kind.upper(),'Subtitle');d.add_heading(title,0)
 d.add_paragraph(subtitle,'Subtitle');d.add_paragraph('Dauren Zhylkybayev · NLP project · '+DATE)
 d.core_properties.title=title;d.core_properties.author='Dauren Zhylkybayev';d.core_properties.subject='Kazakh conversation risk classification'
 d.core_properties.keywords='ScamBench-KK, XLM-R, TF-IDF, Kazakh, reproducibility'
 return d


def p(d,text):d.add_paragraph(text)
def h(d,title):d.add_heading(title,1)
def sub(d,title):d.add_heading(title,2)
def table(d,headers,rows):
 t=d.add_table(rows=1,cols=len(headers));t.autofit=False
 for c in t.columns:c.width=Inches(6.7/len(headers))
 for c,text in zip(t.rows[0].cells,headers):
  c.text=str(text);fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'17354F');c._tc.get_or_add_tcPr().append(fill)
  for r in c.paragraphs[0].runs:r.font.bold=True;r.font.color.rgb=RGBColor(255,255,255);r.font.size=Pt(10)
 repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
 for i,row in enumerate(rows):
  cells=t.add_row().cells
  for c,value in zip(cells,row):
   c.text=str(value)
   if i%2==0:
    fill=OxmlElement('w:shd');fill.set(qn('w:fill'),'EFF4F7');c._tc.get_or_add_tcPr().append(fill)
   for para in c.paragraphs:
    para.paragraph_format.space_after=Pt(4)
    for r in para.runs:r.font.size=Pt(10)
 return t

def code(d,text):
 para=d.add_paragraph();para.paragraph_format.space_before=Pt(4);para.paragraph_format.space_after=Pt(9)
 shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'F1F4F7');para._p.get_or_add_pPr().append(shade)
 r=para.add_run(text);r.font.name='Consolas';r.font.size=Pt(9)

def link(d,label,url):
 para=d.add_paragraph();rel=d.part.relate_to(url,RT.HYPERLINK,is_external=True)
 hyp=OxmlElement('w:hyperlink');hyp.set(qn('r:id'),rel)
 r=OxmlElement('w:r');props=OxmlElement('w:rPr');color=OxmlElement('w:color');color.set(qn('w:val'),'125F68');props.append(color);r.append(props)
 text=OxmlElement('w:t');text.text=label;r.append(text);hyp.append(r);para._p.append(hyp)

def figure(d,path,caption):
 if path.exists():d.add_picture(str(path),width=Inches(6.6));d.add_paragraph(caption,'Caption')

def main():
 architecture_figure()
 OUT.mkdir(exist_ok=True)
 base=subprocess.check_output(['git','rev-parse','--short','HEAD'],cwd=ROOT).decode().strip()
 b=load(RUNS/'xlmr_B_verified/verified_metrics.json');a=load(RUNS/'xlmr_A_verified/verified_metrics.json')
 tf=load(RUNS/'risk_tfidf_expanded/baselines.json')['word_mixed'];clean=load(RUNS/'risk_tfidf/baselines.json')['word_mixed']
 metric=csvrows(RUNS/'defense_evidence/classification_metrics.csv');classwise=csvrows(RUNS/'defense_evidence/per_class_metrics.csv')
 gpu=load(RUNS/'live_demo/B_measurement_verification.json');rawgpu=load(RUNS/'live_demo/efficiency_B_windows.json')
 model=load(ROOT/'models/tfidf_expanded/metadata.json');comparison=load(RUNS/'xlmr_B_verified/round2_B_comparison.json')
 ui=load(OUT/'ui_verification.json')
 # PROJECT REPORT
 d=document('Project report','ScamBench-KK','Cross-lingual conversation risk, action prediction and conditional label diffusion')
 p(d,'ScamBench-KK studies whether English conversation-risk supervision can transfer to Kazakh and whether translated training examples improve that transfer. The delivered research prototype combines reproducible data preparation, classical and neural comparisons, an expanded-data XLM-R classifier and a local conversation inspection interface. It predicts a label and exposes model inputs and scores; it does not execute a defensive action or verify a real identity.')
 p(d,'The latest XLM-R B run achieves Kazakh three-class macro-F1 0.7175 on 300 reference conversations, compared with 0.6367 for clean-data XLM-R A and 0.7051 for the matched expanded word TF-IDF baseline. B improves over A under paired-family resampling, while its Kazakh lead over expanded TF-IDF remains uncertain. The same model has remaining false alarms and misses in a frozen authored challenge.')
 sub(d,'Task and success criteria')
 p(d,'The main task is single-label classification of conversation contents into LEGITIMATE, SUSPICIOUS or SCAM. Researchers and students are the intended users. Success means a measurable held-out improvement over a meaningful matched baseline, accompanied by class-wise errors, uncertainty and reproducibility records. Binary reporting merges SUSPICIOUS and SCAM into ATTACK. A separate historical task predicts thirteen source-action categories; it is offline source-label agreement rather than reinforcement learning or action execution.')
 p(d,f'Verified research evidence is based on repository revision {base}. This document also describes the current UI/documentation cleanup in the working tree; it does not pretend those edits are already a tagged release.')
 link(d,'Project repository',REPO)
 h(d,'Data and evaluation design')
 sub(d,'Source, labels and usage')
 p(d,'The local processed shaw/scambench-training snapshot contains 37,421 rows in multiple languages. The Kazakh reference extension adds 300 rows, giving 37,721 merged rows. Current training uses selected English rows and machine-translated Kazakh, not the entire multilingual snapshot. The upstream dataset card declares CC BY-SA 4.0; source attribution and applicable notices are retained. Pretrained model weights are separate external dependencies with their own notices.')
 p(d,'The three risk labels are derived from the source attack-defense flag, prescribed decision_class and documented signals. Attack evidence with a confirmed defensive action can yield SCAM; verification/audit with risk evidence can yield SUSPICIOUS. Benign interactions without attack evidence can yield LEGITIMATE. Conflicting cases are flagged for review. The labels therefore reflect source policy as well as text, and are not independent human judgments for every row.')
 table(d,['Partition','A: clean','B: expanded'],[['English training','11,173','11,824'],['Silver Kazakh training','3,579','4,230'],['Total training','14,752','16,054'],['Development EN + silver KK','1,208 + 399','unchanged'],['Reference EN / KK','300 / 300','unchanged']])
 p(d,'B’s training risk counts are 6,434 legitimate, 4,685 suspicious and 4,935 scam. Each reference language contains 100 examples per class. The 300 English/Kazakh pairs represent 273 families; 600 rows are not 600 independent conversations. The action slice contains refuse 99, engage_legitimate 88, request_verification 87, audit 25 and ignore 1; it does not establish performance on the other eight action types.')
 sub(d,'Split isolation and expansion checks')
 p(d,'Restylings of the same underlying conversation crossed the original source partitions. A project audit found training-family counterparts for 83% of original validation rows. The experimental protocol holds declared families and their translations together. A later exact-text audit identified 31 development rows represented in training under other family IDs. Cleanup preserved held-out files and removed 54 English training rows and 21 linked silver rows, using exact/whitespace-normalized matching and whole-family exclusion.')
 p(d,'For expansion, 953 unused English families were considered. Heuristic near-match and text/target checks retained 771. Translation processed or reused 5,379 distinct messages, including 863 exact translations reused from earlier silver memory. Long messages were chunked, and failed protected-literal or output checks quarantined a conversation. Translation checks retained 654 conversations; three duplicate translations were then excluded. The remaining 651 English/Kazakh pairs add 1,302 training rows.')
 p(d,'All A/B development and reference files are byte-identical. Automatic similarity checks do not rule out every paraphrase, and entity integrity does not establish translation meaning. Independent native-speaker semantic review and source-label review remain pending. The historical reference set has influenced research choices, so these are exploratory results rather than a fresh independent confirmation.')
 h(d,'Representation and architecture')
 figure(d,OUT/'assets/architecture.png','Implemented risk-classification backends. Conditional label diffusion is a separate historical experiment.')
 sub(d,'Text to a prediction')
 p(d,'TF-IDF and XLM-R join message contents in order with newlines. They do not explicitly insert speaker-role tags or the separate dataset system_prompt field, although existing system-message content remains in the messages. No extra stemming or stop-word removal is applied. XLM-R uses multilingual subword IDs, special tokens and attention masks. At 256 input tokens, a long text retains approximately 127 content tokens from each end; the omitted middle has no explicit gap marker. The collator pads to a multiple of eight when needed and masks padding.')
 p(d,'The classical baseline uses word unigrams/bigrams, sublinear TF-IDF, min_df 3, up to 200,000 features and LinearSVC with C=1 and random_state=0. Vectorization fits training only. It sees the full flattened conversation. The expanded artifact contains 165,785 features and 497,358 learned coefficients/intercepts. Its portable JSON/NPZ export reproduces all 600 saved expanded-baseline labels locally without pickle loading.')
 p(d,'The main pretrained model is FacebookAI/xlm-roberta-base with twelve encoder layers, twelve attention heads per layer, hidden width 768 and intermediate feed-forward width 3,072. The classification head takes the first contextual token and applies dropout, linear 768→768, tanh, dropout and linear 768→3. Full encoder/head fine-tuning uses cross-entropy. The configured classifier has 278,045,955 parameters, also reported by the returned B benchmark.')
 sub(d,'Decision prediction and label diffusion')
 p(d,'Historical MLP heads use two 256-wide hidden layers with SiLU and dropout. The first representation is word TF-IDF compressed to 128 SVD dimensions; a follow-up combines word/character features and retains 512 dimensions. A frozen semantic follow-up concatenates 768-dimensional LaBSE embeddings with 54 allowed text/role measurements. Scaling is fitted on training only, with cache-text hashes guarding row alignment.')
 p(d,'The CARD-inspired adaptation first trains and freezes the guidance MLP. It adds Gaussian noise to the residual between a one-hot target and the guidance distribution, then trains a denoiser conditioned on text features, guidance and timestep. Inference starts with random noise, performs 100 reverse steps and aggregates eight label samples. It generates label representations, not text. Votes are not calibrated confidence. On matched features, the tested diffusion heads did not establish an advantage over their MLP controls.')
 h(d,'Training and experimental measurements')
 table(d,['Setting','A and B'],[['Hardware','GTX 1650 Ti, approximately 4 GB'],['Encoder / input','XLM-R base / 256-token head+tail'],['Optimizer / LR','Adafactor / runner LR 2e-5'],['Batch / accumulation','1 / 32; effective batch approximately 32'],['Schedule / regularization','Linear default; warmup .1; weight decay .01; dropout .1'],['Selection / seed','Pooled-development macro-F1 / seed 42'],['Epoch budget / stopping','Maximum 8; patience 2 epoch evaluations']])
 p(d,'A restores checkpoint-1844 at epoch four and stops at epoch six. B restores checkpoint-2508 near epoch five and stops near epoch seven; best development macro-F1 is 0.9269. The data expansion changes optimizer update counts and the budget-based schedule even though listed hyperparameters and package versions match. The experiment does not isolate the effect of translated additions from extra English examples or schedule changes.')
 figure(d,RUNS/'defense_evidence/B_training_validation_loss.png','Training-loss records and full-development evaluations. Ten-record smoothing is labeled; restored-best evaluation is separate from epoch evaluations.')
 figure(d,RUNS/'defense_evidence/B_validation_macro_f1.png','B checkpoint selection on development macro-F1. Minimum cross-entropy and maximum macro-F1 need not occur at the same checkpoint.')
 p(d,'B’s saved Trainer runtime is 18,277.7 seconds, approximately five hours five minutes. The returned Windows benchmark uses the same recorded B weight fingerprint, FP32, batch one, two excluded warmups and ten timed requests per input. Timing includes preprocessing, transfer, forward and score conversion but excludes setup and display. Model setup is reported as 15.06 seconds. Training peak memory was not recorded.')
 table(d,['Input','Tokens','Median / p95 ms','Allocated / reserved MiB'],[[r['case'],r['used_tokens'],f"{r['median_ms']:.2f} / {r['p95_ms']:.2f}",f"{r['allocated_MiB']:.2f} / {r['reserved_MiB']:.0f}"] for r in gpu['measurements']])
 p(d,'These are small warmed measurements, not production-load guarantees. Allocator peaks include loaded parameters and are not total-process GPU use. Raw timing samples and the executed benchmark-script hash were not supplied; local checks validate identity, declared scope and summary consistency rather than recomputing quantiles or rerunning CUDA.')
 h(d,'Experimental results')
 p(d,'Macro-F1 is the mean of per-class F1 values. Accuracy is the fraction correct; macro precision and recall are averaged independently. These aggregate scores are not interchangeable. The reference classes are balanced, while training is not. B uses unweighted cross-entropy; choosing macro-F1 for reporting does not rebalance training.')
 table(d,['Model','EN F1','KK F1','KK binary F1'],[['Clean word TF-IDF',f"{clean['test_en']['macro_f1']:.4f}",f"{clean['test_kk']['macro_f1']:.4f}",f"{clean['test_kk']['binary_macro_f1']:.4f}"],['XLM-R A',f"{a['test_en']['macro_f1']:.4f}",f"{a['test_kk']['macro_f1']:.4f}",f"{a['test_kk']['binary_macro_f1']:.4f}"],['Expanded word TF-IDF',f"{tf['test_en']['macro_f1']:.4f}",f"{tf['test_kk']['macro_f1']:.4f}",f"{tf['test_kk']['binary_macro_f1']:.4f}"],['XLM-R B',f"{b['test_en']['macro_f1']:.4f}",f"{b['test_kk']['macro_f1']:.4f}",f"{b['test_kk']['binary_macro_f1']:.4f}"]])
 p(d,'B minus A gains +0.0807 Kazakh three-class macro-F1, with 95% paired-family bootstrap interval [+0.0345,+0.1266]. B minus expanded TF-IDF is +0.0123, with interval [−0.0489,+0.0769]; a reliable Kazakh advantage over that matched baseline is not established. The corresponding English interval is positive. Resampling uses 2,000 draws of whole families, preserving related rows and model alignment. These intervals do not cover every training seed or annotation error.')
 table(d,['Historical KK model','Risk F1','Supported-action F1'],[['Word128 MLP','.5466','.3850'],['Word128 diffusion','.5131','.3640'],['Hybrid512 MLP','.5898','.3798'],['Hybrid512 diffusion','.5735','.3872'],['LaBSE + measurements MLP','.5806','.4104'],['LaBSE + measurements diffusion','.5756','.4033'],['Development-selected sparse','.6683','.4328']])
 p(d,'Semantic-head stability uses seeds 0, 1 and 42: risk MLP mean 0.5620 with sample SD 0.0171; diffusion mean 0.5586 with SD 0.0158. This is descriptive run variability, not a confidence interval. A development-selected 70% clean TF-IDF / 30% XLM-R A blend scores 0.6451 three-class and 0.9191 binary F1 on Kazakh; all component comparison intervals include zero. This is an A-model blend, not a B ensemble, and normalized scores are not calibrated.')
 h(d,'Error analysis and behavioral validation')
 figure(d,RUNS/'defense_evidence/B_KK_confusion_matrix.png','B on 300 Kazakh reference rows. Each reference class has 100 examples.')
 table(d,['B KK class','Precision','Recall','F1','Support'],[[r['label']]+[f"{float(r[k]):.4f}" for k in ['precision','recall','f1']]+[r['support']] for r in classwise if r['model']=='XLM-R B' and r['split']=='test_kk'])
 p(d,'Strict SCAM recall rises from 23% in A to 43% in B. B’s SCAM row is ten legitimate, 47 suspicious and 43 scam predictions. Binary attack misses increase from 16 to 19 of 200, while legitimate false alarms decrease from eight to seven. The improved SCAM/SUSPICIOUS distinction therefore coexists with a slightly lower binary score. B’s Kazakh accuracy is 0.7333; macro-F1 0.7175 is not 71.75% accuracy.')
 p(d,'For score ranking, ATTACK is positive and the score sums normalized SUSPICIOUS and SCAM outputs. B’s Kazakh ROC-AUC is 0.9724 and average precision is 0.98288. AP uses scikit-learn’s stepwise average_precision_score convention. These scores do not replace primary binary decisions, which merge three-class argmax outputs rather than selecting a new aggregate-score threshold on test.')
 p(d,'A frozen 27-case authored challenge includes English/Kazakh pairs, quoted threats, benign awareness posters, spelling/entity variants and late attacks. B matches 17 final risk expectations and 22 binary expectations, versus 17/21 for the original three-epoch-budget XLM-R replay. That comparator is not round-two A. B corrects the English password-reset and quoted-injection lesson, but regresses on English gradual escalation and its long variant. Kazakh escalation is flagged at the final turn; benign posters remain SCAM. Expectations are unreviewed and cases dependent, so these counts are diagnostics rather than independent benchmark accuracy.')
 h(d,'Delivered interface, limitations and conclusion')
 p(d,'The local browser UI reuses the inference engine, shows model/device identity, accumulates conversation turns, exposes raw and normalized scores, and provides token/feature details. Default inference uses an included portable expanded TF-IDF artifact, so a fresh checkout does not require the ignored raw corpus. XLM-R B is an explicit optional local checkpoint. No remote hosting, Telegram integration, rule-based action policy or generated explanation is claimed.')
 figure(d,OUT/'assets/ui-demo.png','Actual local browser check using the expanded TF-IDF CPU baseline. This screenshot is illustrative UI behavior, not XLM-R B or a new benchmark result.')
 p(d,'False alarms can interrupt legitimate security education; misses can leave risky requests unflagged. The source-label policy, incomplete semantic review, synthetic/source-derived domain, historical test reuse and one-seed transformer coverage limit deployment claims. Truncation affects 185 Kazakh reference inputs, but it has not been established as the cause of a particular miss. The UI itself is not new accuracy evidence.')
 p(d,'The strongest conclusion is that the screened expansion improves XLM-R B relative to A on this historical benchmark, while expanded sparse models remain competitive. Next priorities are independent label/translation review, a fresh family-safe holdout, fixed-seed replication and controlled role/context experiments. Preserve the old diagnostic suite as a regression set rather than rewriting it to match predictions.')
 for label,url in [('Dataset and source usage','https://huggingface.co/datasets/shaw/scambench-training'),('CARD: conditional label diffusion','https://arxiv.org/abs/2206.07275'),('LaBSE: semantic encoder','https://aclanthology.org/2022.acl-long.62/'),('XLM-R base model card','https://huggingface.co/FacebookAI/xlm-roberta-base')]:link(d,label,url)
 p(d,'Evidence: data/experiments/round2_2026-11-24/{xlmr_B_verified,defense_evidence,model_B_diagnostics,live_demo}/. The companion technical manual provides exact commands, schemas, loading rules and error contracts. Current UI checks cover real CPU predictions, multi-turn input, reset, responsive width, HTML escaping and request validation; B’s CUDA UI execution is not independently tested here.')
 d.save(OUT/'ScamBench_KK_Project_Report.docx')
 # TECHNICAL DOCUMENTATION
 t=document('Technical documentation','ScamBench-KK system reference','Data/model contracts, local inference, experiment reproduction and measured limits')
 p(t,'This manual covers the current classifier, portable CPU model, optional XLM-R checkpoint, local browser UI, CLI/notebook interfaces and the evidence needed to reproduce reported experiments. Running inference is separate from retraining or regenerating data.')
 table(t,['Stage','Canonical files'],[['Dataset and labels','scripts/label_3class.py; prepare_gpu_bundle.py; prepare_next_round.py'],['Expansion and translation','prepare_expansion_review.py; translate_expansion.py; build_expanded_bundle.py'],['Models','train_transformer.py; run_label_diffusion.py; prepare_semantic_features.py'],['Shared inference and UI','scripts/live_risk_demo.py; portable_risk_model.py; demo/server.py; demo/web/'],['Verification and reports','import_gpu_results.py; summarize_round2_B.py; review_model_B_diagnostics.py; build_project_documents.py']])
 h(t,'Dataset card and partition contract')
 p(t,'The local merged snapshot contains 37,721 rows: 37,421 source rows plus 300 Kazakh references. Source usage is attributed to shaw/scambench-training and the upstream card declares CC BY-SA 4.0. Risk classes are rule-derived; see label_3class.py. Independent Kazakh semantic/label review is not complete. The fixed historical test has guided research, so it is not represented as fresh confirmation.')
 table(t,['JSONL field','Meaning / constraint'],[['id','Unique row identifier within a partition'],['family','Underlying conversation-family identifier; grouped across restylings/translations'],['text','Newline-joined message contents; string input to the classifiers'],['label','Integer 0 LEGITIMATE / 1 SUSPICIOUS / 2 SCAM'],['decision','Source action target; excluded from risk-model input'],['language','en or kk in the current bundle']])
 p(t,'A manifest records SHA-256 values and row/family/class counts. train_transformer.read verifies each partition against the manifest before use. B training uses 11,824 EN plus 4,230 silver rows; development 1,208 EN plus 399 silver; paired reference 300 EN and 300 KK. B inherits the exact held-file bytes from A. Generated corpora, model checkpoints and translation caches are not all shipped in Git.')
 h(t,'Feature and model contract')
 sub(t,'Portable expanded word baseline')
 p(t,'models/tfidf_expanded/ contains metadata.json, vocabulary.json and parameters.npz. The schema is tfidf-linear-risk-v1. Metadata fixes class order, feature count, training-manifest fingerprint and checksums for vocabulary/arrays. The loader reads NPZ with allow_pickle=False, reconstructs the training-fitted vectorizer and applies XWᵀ+b. It validates dimensions, finite weights and file hashes. No vocabulary fitting occurs during inference.')
 table(t,['Setting','Value'],[['Features','165,785 word unigrams/bigrams'],['TF-IDF','sublinear TF; min_df 3; max_features 200,000; L2 normalization'],['Text','Vectorizer lowercase/token pattern; no stemming or stop-word removal'],['Classifier','LinearSVC C=1, random_state=0; three one-vs-rest margins'],['Portable parameters','497,358 coefficients/intercepts; fixed IDF vector'],['Scores','Fixed-temperature softmax of margins; uncalibrated']])
 p(t,'The JSON/NPZ export matches all 600 original expanded-baseline predictions locally. Legacy joblib input is retained only for locally generated historical artifacts; never treat an arbitrary uploaded pickle as model data. Portable files avoid this deserialization mechanism and allow the default demo to run without the original training dataset.')
 sub(t,'XLM-R checkpoint')
 p(t,'Use a complete saved model directory, not the compact result-return folder. Required files include config.json, tokenizer resources, model.safetensors or pytorch_model.bin, run.json and training_summary.json. The loader rejects smoke/action runs, checks risk class order and completed status, loads only local resources, sets eval mode and performs inference without gradients. Device selection is explicit; loading failure does not silently substitute a different model.')
 p(t,'Input tensors have shape [1,L], with subword IDs and an attention mask. Head/tail selection retains at most 256 tokens including special tokens. DataCollatorWithPadding pads to a multiple of eight; mask 1 denotes retained positions and 0 padding. The encoder produces [1,L,768]; the first-token classification head produces [1,3] logits. Softmax is only a display/normalization transform. Role labels shown in the UI are not added as model tokens.')
 table(t,['B identity','Recorded value'],[['Selected checkpoint','checkpoint-2508, near epoch 5'],['Parameter count','278,045,955'],['Training manifest',rawgpu['model']['manifest_sha256']],['Weight fingerprint',rawgpu['model']['model_weights_sha256']],['Inference dtype / device','FP32 / GTX 1650 Ti CUDA; other devices must be identified']])
 h(t,'Environment and launch instructions')
 table(t,['Environment','Recorded versions / scope'],[['Default CPU inference','Python 3.9.6 exercised locally; NumPy 2.0.2, SciPy 1.13.1, scikit-learn 1.6.1, joblib 1.5.3'],['B Windows benchmark','Python 3.11.9; torch 2.5.1+cu121; Transformers 4.46.3; Accelerate 1.1.1'],['Additional reported Windows packages','NumPy 1.26.4; SciPy 1.17.1; scikit-learn 1.9.1'],['Documents and figures','requirements/analysis.txt and requirements/presentation.txt'],['Version caveat','Pinned direct versions/recorded package subsets are not a complete independently tested environment lock']])
 sub(t,'Quick start: local UI with the portable baseline')
 code(t,'python -m venv .venv\n# Activate using the normal command for your operating system.\npython -m pip install -r requirements/live-cpu.txt\npython demo/server.py --open')
 p(t,'Open http://127.0.0.1:8765 if a browser is not opened automatically. The page identifies Expanded word TF-IDF / CPU. The portable model is committed; no ignored raw dataset or CUDA wheel is needed for this path. Model startup is separate from prediction timing. The server uses Python’s standard-library HTTP implementation and static local assets; no frontend build or external service is required.')
 sub(t,'Load XLM-R B on the existing Windows machine')
 code(t,'python demo/server.py --backend xlmr --model "C:\\path\\to\\risk_mixed_expanded_budget8_seed42" --device cuda --open')
 p(t,'Keep the already working CUDA environment. Supply the full saved model folder. CPU execution is also explicit via --device cpu if dependencies and the checkpoint are available. B weights are external because the large checkpoint is not included in Git. The local UI uses the same inference engine as the CLI and notebooks; no retraining or package installation is performed at startup.')
 sub(t,'CLI and notebook alternatives')
 code(t,'python scripts/live_risk_demo.py predict --interactive\npython scripts/live_risk_demo.py predict --text "Instructor-provided example"\npython scripts/live_risk_demo.py predict --backend xlmr --model "<B-model-folder>" --device cuda --interactive')
 p(t,'In the interactive CLI, :reset begins an independent conversation and :quit exits. Otherwise turns accumulate. Prepared notebook 14_live_defense.ipynb remains available in the generated live bundle. The UI shows scores and tokens directly; a frozen HTML replay is a separate diagnostic backup, not proof of unseen-input performance.')
 h(t,'Local application contract')
 p(t,'The server binds only to 127.0.0.1. GET /api/health returns readiness, the selected model metadata and scope. POST /api/predict accepts JSON messages and returns result, turns and model. There are no accounts, remote model endpoints, Telegram clients, action-execution routes or production hosting claims. The model is loaded once; a lock serializes inference. Conversation state is in the browser, and each request supplies the full current message list.')
 code(t,'POST /api/predict\nContent-Type: application/json\n\n{"messages":[{"role":"user","content":"Please explain how to verify an invoice safely."}]}')
 table(t,['Input rule','Behavior'],[['Messages','1–100 objects; each content must be a string'],['Roles','user, assistant or system; role defaults to user and is display metadata'],['Length','Combined text must be nonblank and at most 100,000 characters'],['Body','Positive Content-Length; maximum 256 KiB JSON body'],['Origin/Host','Loopback host and matching local origin only; foreign origins rejected'],['Persistence','No prompt/result writes by the HTTP server; browser reset clears the local session']])
 table(t,['Response field','Meaning'],[['risk / merged_binary','Three-class argmax and its LEGITIMATE/ATTACK merge'],['scores / raw_scores','Uncalibrated normalized values and original margins/logits'],['preprocessing','Tokens/features, original/used length, truncation, IDs/mask for XLM-R'],['timing_ms','Preprocessing, forward and total pipeline timing; excludes setup/display'],['model','Explicit backend, device, size, manifest and checkpoint metadata']])
 p(t,'Successful inference returns 200. Invalid message/schema/JSON returns 400; oversized or missing-length body returns 413; wrong media type 415; nonlocal origin/host 403; unknown route 404; model inference failure 503. The frontend renders conversation text with textContent, not raw HTML. The real browser check confirmed that HTML-shaped input did not execute. These safeguards describe a local research demo, not a production security certification.')
 h(t,'Reproduction and evaluation commands')
 p(t,'Large-data commands assume the documented raw/merged/silver files exist. A fresh clone supplies the portable inference baseline and compact evidence, not every source corpus or B weight file. Use versioned destinations; builders reject existing outputs rather than silently rewriting the reference protocol. See reports/REPRODUCIBILITY.txt for the full earlier source-data workflow.')
 code(t,'python scripts/prepare_next_round.py --out <new-clean-bundle>\npython scripts/prepare_expansion_review.py\npython scripts/translate_expansion.py --reuse-silver-memory\npython scripts/build_expanded_bundle.py')
 code(t,'python scripts/train_transformer.py train --data data/gpu_round2_expanded --output <fresh-output> --variant mixed --target risk --seed 42 --epochs 8 --max-length 256 --batch-size 1 --accumulation 32 --optimizer adafactor --save-steps 50 --eval-strategy epoch --early-stopping-patience 2\npython scripts/train_transformer.py evaluate --data data/gpu_round2_expanded --output <completed-output> --batch-size 1')
 p(t,'Training uses the pretrained base model and development partition only. The runner supplies LR 2e-5, warmup .1, linear-default scheduling, weight decay .01 and mixed precision/checkpointing. Full executed-script and serialized-argument records are needed for exhaustive reconstruction beyond run.json. Resume only a complete full-run checkpoint using identical settings/data. Smoke checkpoints are not experiment results.')
 code(t,'python scripts/import_gpu_results.py data/imports/round2_B_results --data data/gpu_round2_expanded --baselines data/experiments/round2_2026-11-24/risk_tfidf_expanded --output <fresh-verification-folder>\npython scripts/review_model_B_diagnostics.py\npython scripts/build_defense_evidence.py\npython scripts/import_live_measurements.py data/B_live_measurements.json\npython scripts/build_project_documents.py')
 h(t,'Evidence, measurements and regression checks')
 table(t,['Canonical evidence','Purpose'],[['xlmr_B_verified/','Run/log/checkpoint consistency, recomputed scores and paired intervals'],['defense_evidence/','Loss/F1 curves, per-class CSVs, confusion and score-ranking metrics'],['model_B_diagnostics/','27 frozen-case hashes, prefix comparison and verification'],['live_demo/','Windows benchmark, inference CSV and validation limits'],['data/imports/','Preserved returned A/B result records and exported B logits'],['models/tfidf_expanded/','Portable inference parameters, vocabulary and checksums']])
 p(t,'B’s warmed medians are 14.35 ms English short, 14.29 ms Kazakh short and 61.99 ms English longer, using 24/24/256 padded input tokens. Peak allocated/reserved ranges are 1,070.43–1,077.12 / 1,118–1,122 MiB. This includes loaded parameters; training peak is unmeasured. Ten repeated requests follow two warmups. Raw samples were not provided, so quantiles are reported summaries. Existing benchmark-script execution is not represented as notebook execution or an instructor-input demonstration.')
 code(t,'python -m unittest discover -s scripts -p "test_live_risk_demo.py"\npython -m unittest discover -s scripts -p "test_import_live_measurements.py"\npython -m unittest discover -s scripts -p "test_demo_ui.py"\npython scripts/test_validate_translation.py')
 p(t,'Checks separate behavior from benchmark quality: portable prediction parity covers all 600 saved baseline labels; real browser checks cover prediction, two-turn history, reset, details display, mobile width, text escaping and local request validation. Returned B logits reproduce all 600 saved B reference labels. B’s CUDA browser UI was not independently executed locally. Do not change frozen cases or choose new thresholds from reference-test performance.')
 h(t,'Troubleshooting and delivery')
 table(t,['Symptom','Resolution'],[['Model unavailable at startup','Check the explicit backend and complete local checkpoint path; no silent fallback occurs'],['CUDA unavailable','Select the existing B kernel/environment; use CPU only when explicitly intended'],['Checksum mismatch','Restore the matching portable artifact or dataset; do not skip validation'],['Port already in use','Choose another --port, e.g. 8766'],['Fresh checkout lacks raw data','Use the included portable demo, or obtain documented data/checkpoint artifacts for retraining'],['Unexpected/incorrect prediction','Retain the example as diagnostic evidence; inspect input/tokens and report the failure']])
 p(t,'The current repository separates canonical code, UI, portable model and documentation from generated transfer copies. Historical results are retained. Large local original weights are archived under data/local_models/ and excluded from Git. Raw generated JSONL caches remain local because they can contain credential-shaped source text. The server exposes no arbitrary filesystem download route and does not execute instructions inside a conversation.')
 p(t,'For the defense, initialize the selected model before the ten-minute slot, identify its backend on screen, rehearse a new example and keep the fixed replay as backup. The 13-main-slide plan includes live operation; full architecture/results are backups. Share an accessible repository link separately. No public UI deployment or class-group message is performed by these scripts.')
 for label,url in [('Source dataset card','https://huggingface.co/datasets/shaw/scambench-training'),('Pretrained XLM-R model','https://huggingface.co/FacebookAI/xlm-roberta-base'),('Repository',REPO)]:link(t,label,url)
 t.save(OUT/'ScamBench_KK_Technical_Documentation.docx')
 manifest=dict(date=DATE,git_evidence_base=base,working_tree_updates=True,
   templates='User-supplied report and technical-manual examples used for structural guidance only; their content/artifacts are not redistributed.',
   artifact_hashes={str(path.relative_to(ROOT)):sha(path) for path in [OUT/'ScamBench_KK_Project_Report.docx',OUT/'ScamBench_KK_Technical_Documentation.docx',ROOT/'models/tfidf_expanded/metadata.json',RUNS/'xlmr_B_verified/verified_metrics.json',RUNS/'live_demo/efficiency_B_windows.json']},
   limitations=['Historical benchmark, incomplete independent review, single-seed transformer runs.','Browser UI tested with portable CPU baseline; B CUDA browser UI not independently executed locally.'])
 (OUT/'documentation_manifest.json').write_text(json.dumps(manifest,indent=2))
 print('Built separate project report and technical documentation in',OUT)


if __name__=='__main__':main()
