"""Build the detailed editable defense deck from verified experiment artifacts."""
import csv
import json
import pathlib

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/deadline_2026-11-23'
OUT=RUNS/'submission'
NAVY='142D4E'; BLUE='2667A8'; TEAL='087F8C'; ORANGE='B95B20'; INK='243447'; GRAY='536579'; PALE='EDF3F8'; WHITE='FFFFFF'


def load(p): return json.loads(p.read_text(encoding='utf-8'))
def rgb(s): return RGBColor.from_string(s)


class Deck:
    def __init__(self):
        self.p=Presentation(); self.p.slide_width=Inches(13.333); self.p.slide_height=Inches(7.5)
        self.outline=[]
    def text(self,s,t,x,y,w,h,size=20,color=INK,bold=False):
        b=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        tf=b.text_frame; tf.word_wrap=True
        tf.margin_left=Inches(.02); tf.margin_right=Inches(.02)
        tf.margin_top=0; tf.margin_bottom=0
        for i,line in enumerate(str(t).split('\n')):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
            p.text=line; p.font.name='Aptos'; p.font.size=Pt(size); p.font.bold=bold; p.font.color.rgb=rgb(color)
            p.space_after=Pt(7)
        return b
    def slide(self,title,subtitle,notes,source='Saved experiment artifacts; 23 November 2026',appendix=False):
        s=self.p.slides.add_slide(self.p.slide_layouts[6])
        s.background.fill.solid(); s.background.fill.fore_color.rgb=rgb(WHITE)
        bar=s.shapes.add_shape(MSO_SHAPE.RECTANGLE,0,0,Inches(13.333),Inches(.13)); bar.fill.solid();bar.fill.fore_color.rgb=rgb(TEAL);bar.line.fill.background()
        self.text(s,('APPENDIX  /  ' if appendix else '')+'SCAMBENCH–KK',.5,.28,12,.22,10,TEAL,True)
        self.text(s,title,.5,.68,12.3,.66,29,NAVY,True)
        self.text(s,subtitle,.52,1.43,12.1,.58,16,GRAY)
        self.text(s,source,.52,7.04,11.7,.25,9,GRAY)
        self.text(s,str(len(self.p.slides)),12.35,7.02,.45,.25,11,GRAY)
        s.notes_slide.notes_text_frame.text=notes+'\n\nEvidence: '+source
        self.outline.append((len(self.p.slides),title,notes))
        return s
    def card(self,s,title,body,x,y,w=3.75,h=2.1,color=BLUE):
        b=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,Inches(x),Inches(y),Inches(w),Inches(h))
        b.fill.solid(); b.fill.fore_color.rgb=rgb(PALE);b.line.fill.background()
        self.text(s,title,x+.18,y+.16,w-.36,.65,20,color,True)
        self.text(s,body,x+.18,y+.91,w-.36,h-1.02,17)
    def takeaway(self,s,t):
        self.text(s,t,.7,6.3,11.95,.58,18,TEAL,True)
    def flow(self,s,items,y=2.5):
        n=len(items); gap=.35; w=(12.1-(n-1)*gap)/n
        for i,(title,body) in enumerate(items):
            x=.6+i*(w+gap)
            self.card(s,title,body,x,y,w,2.3)
            if i<n-1:
                a=s.shapes.add_shape(MSO_SHAPE.CHEVRON,Inches(x+w+.07),Inches(y+.94),Inches(.22),Inches(.35));a.fill.solid();a.fill.fore_color.rgb=rgb(TEAL);a.line.fill.background()
    def table(self,s,headers,rows,y=2.1,widths=None,size=17):
        widths=widths or [12.1/len(headers)]*len(headers)
        # Reserve enough height for wrapped cells, including the conversation excerpts.
        def lines(value,width):
            count=0
            for paragraph in str(value).split('\n'):
                limit=max(1,int((width-.3)*72/(size*.53)))
                used=0; n=1
                for word in paragraph.split():
                    if used and used+1+len(word)>limit:n+=1;used=0
                    used+=len(word)+(1 if used else 0)
                count+=n
            return count
        heights=[max(.48,(max(lines(v,w) for v,w in zip(row,widths))*size*1.25+12)/72)
                 for row in [headers]+rows]
        totalh=sum(heights)
        if y+totalh>6.18:
            raise ValueError('Table exceeds available slide height; split it across slides')
        t=s.shapes.add_table(len(rows)+1,len(headers),Inches(.6),Inches(y),Inches(12.1),Inches(totalh)).table
        if widths:
            for c,w in zip(t.columns,widths): c.width=Inches(w)
        for i,row in enumerate([headers]+rows):
            t.rows[i].height=Inches(heights[i])
            for j,v in enumerate(row):
                c=t.cell(i,j);c.text=str(v);c.margin_left=Inches(.12);c.margin_top=Inches(.06)
                c.fill.solid();c.fill.fore_color.rgb=rgb(NAVY if i==0 else (PALE if i%2 else WHITE))
                for p in c.text_frame.paragraphs:
                    p.font.size=Pt(size);p.font.name='Aptos';p.font.bold=i==0;p.font.color.rgb=rgb(WHITE if i==0 else INK)
        return t
    def chart(self,s,categories,series,maximum=1.0,y=2.12,h=3.9,kind=XL_CHART_TYPE.COLUMN_CLUSTERED):
        d=CategoryChartData();d.categories=categories
        for name,values in series:d.add_series(name,values)
        c=s.shapes.add_chart(kind,Inches(.65),Inches(y),Inches(12),Inches(h),d).chart
        c.has_legend=len(series)>1
        if c.has_legend:c.legend.position=XL_LEGEND_POSITION.BOTTOM;c.legend.font.size=Pt(13)
        c.value_axis.minimum_scale=0;c.value_axis.maximum_scale=maximum;c.value_axis.tick_labels.font.size=Pt(11)
        c.category_axis.tick_labels.font.size=Pt(13)
        c.plots[0].has_data_labels=True;c.plots[0].data_labels.number_format='0.000';c.plots[0].data_labels.font.size=Pt(12)
        c.plots[0].data_labels.position=XL_LABEL_POSITION.OUTSIDE_END
        for series,color in zip(c.series,[BLUE,TEAL,ORANGE]):
            series.format.fill.solid();series.format.fill.fore_color.rgb=rgb(color)
        return c


def build():
    OUT.mkdir(exist_ok=True)
    rows=list(csv.DictReader((OUT/'all_metrics.csv').open()))
    lookup={(r['target'],r['model'],r['language']):r for r in rows}
    def m(model,target='risk',lang='test_kk',metric=None):
        return float(lookup[target,model,lang][metric or ('macro_f1' if target=='risk' else 'supported_macro_f1')])
    verified=load(RUNS/'xlmr_mixed_risk/verification.json')
    assert verified['status']=='verified completed run; metrics recomputed'
    replay=load(RUNS/'challenge_evaluation_xlmr/challenge_results.json')
    cases={r['id']:r for r in replay['results']}
    texts={r['id']:r for r in load(ROOT/'data/conversation_demo_bundle/synthetic_conversations.json')['cases']}
    D=Deck(); S=D.slide
    s=S('Risk detection, decisions and diffusion','Detailed defense • completed experiments and verified model behavior',
        'Introduce the project as an experimental study of Kazakh risk detection and source-action prediction. The original dataset foundation predates today. Today adds comparisons, follow-ups, GPU verification and conversation diagnostics.')
    D.card(s,'0.6675','Kazakh risk macro-F1\nWord TF-IDF + silver',.65,2.5)
    D.card(s,'0.6341','Kazakh risk macro-F1\nFine-tuned XLM-R',4.8,2.5)
    D.card(s,'0.4328','Kazakh action macro-F1\nFive supported actions',8.95,2.5)
    D.takeaway(s,'Translated training data helps; greater model complexity has not established a benchmark gain.')

    s=S('What was already built — and what we added today','Keep earlier dataset contributions separate from today’s experimental work.',
        'The earlier stage created the Kazakh extension, translated examples and family-aware protocol. Today implemented and compared the additional heads, feature experiments, completed fine-tuning and diagnostic replay. Do not claim every project artifact was produced today.')
    D.card(s,'Earlier foundation','Kazakh reference slice\nRisk-label rules\nFamily splits and silver data',.65,2.4,5.8,2.9)
    D.card(s,'Today’s work','Action + diffusion comparisons\nFeature tuning and seed checks\nXLM-R results + demo failures',6.85,2.4,5.8,2.9,TEAL)
    D.takeaway(s,'Output: reproducible predictions, editable report/slides and specific hypotheses to test next.')

    s=S('One conversation, two prediction tasks','The inputs are conversation contents; recorded labels and actions are excluded from model inputs.',
        'Risk classification and action prediction are separate supervised targets. Actions are predicted categories, not operations performed by an agent. Binary risk reporting merges the last two three-class predictions.')
    D.flow(s,[('Conversation','Messages available so far\nFlatten contents into text'),('Risk prediction','LEGITIMATE\nSUSPICIOUS / SCAM'),('Action prediction','Engage / verify / refuse\nAudit and other categories')])
    D.takeaway(s,'Binary reporting: LEGITIMATE versus ATTACK = SUSPICIOUS + SCAM.')

    s=S('What is silver Kazakh data?','Machine-translated text with inherited source labels; human verification is incomplete.',
        'Silver means automatically produced supervision. We translated 3,999 English conversations and inherited their labels: 3,600 train and 399 development. Translation errors can alter cues. The Kazakh reference test also still needs completed native-speaker review.')
    D.flow(s,[('Labeled English','Existing conversation\nRisk + action annotations'),('Machine translation','Translate message contents\nKeep source labels'),('Kazakh silver','3,600 training examples\n399 development examples')])
    D.takeaway(s,'More Kazakh exposure at low annotation cost, with translation and label-quality limitations.')

    s=S('Evaluation: hold conversation families together','Related restylings and their translations stay within one partition.',
        'The original audit found training-family counterparts for 83% of original validation rows. New splits hold families together. The test is paired: 300 English and 300 Kazakh, representing 273 families. It is historical, not a newly held-out confirmatory benchmark.',source='data/gpu_bundle/manifest.json; family-split audit')
    D.card(s,'Training','11,227 English\n+ 3,600 silver Kazakh',.65,2.45)
    D.card(s,'Development','1,208 English\n+ 399 silver Kazakh',4.8,2.45)
    D.card(s,'Paired evaluation','300 English + 300 Kazakh\n100 per risk class / language',8.95,2.45)
    D.takeaway(s,'Fit features on training; select settings on development; compare aligned test predictions.')

    s=S('How to read our scores','Macro-F1 is an average of per-class F1 values, not a percentage of correct predictions.',
        'F1 combines precision and recall. Macro averaging gives equal weight to each evaluated class. Binary and three-class scores answer different questions. For actions we emphasize five supported categories while retaining full thirteen-class scores in raw exports.')
    D.card(s,'Three-class risk','Separate normal, suspicious\nand scam conversations.',.65,2.4)
    D.card(s,'Merged binary','Treat SUSPICIOUS and SCAM\nas one ATTACK category.',4.8,2.4)
    D.card(s,'Supported actions','Average only the 5 actions\nrepresented in this test.',8.95,2.4)
    D.text(s,'Action support: refuse 99 • engage 88 • verify 87 • audit 25 • ignore 1',.8,5.1,11.7,.6,20)
    D.takeaway(s,'A strong binary score can coexist with poor separation of SCAM and SUSPICIOUS.')

    s=S('Experimental design: features versus prediction heads','Use matched features when asking whether diffusion improves the classifier.',
        'The dense comparisons hold features, partitions and checkpoint rule fixed between MLP and diffusion. Changing the representation and head simultaneously cannot isolate the reason for an improvement. XLM-R is a separate end-to-end model, not a matched dense head.')
    D.table(s,['Representation','Prediction heads','Question'],[
        ['Word TF-IDF','Linear SVM','Strong lexical baseline'],
        ['Word128 / Hybrid512','MLP and diffusion','Does the head or representation help?'],
        ['LaBSE768 + 54 measurements','Linear / MLP / diffusion','Does frozen semantic information help?'],
        ['XLM-R tokens','Fine-tuned transformer','Does end-to-end adaptation help?']],widths=[3.7,3.6,4.8])
    D.takeaway(s,'One architecture comparison is not a general ranking of all possible implementations.')

    s=S('TF-IDF + linear SVM: a strong simple baseline','Lexical patterns can be highly predictive in this benchmark.',
        'TF-IDF downweights common terms and emphasizes distinguishing terms. A linear support vector classifier learns class boundaries from sparse vectors. It sees the whole flattened conversation; it does not explicitly model turn dynamics. The feature arrows are conceptual, not a view of learned weights.')
    D.flow(s,[('Conversation','Words and short phrases\nAcross the full text'),('TF-IDF vector','Weighted term frequencies\nSparse numeric features'),('Linear SVM','Learn class boundaries\nPredict risk or action')])
    D.takeaway(s,'Strength: efficient and effective. Limitation: surface cues can trigger false positives.')

    s=S('Silver data closes much of the lexical transfer gap','Same current protocol; Kazakh test macro-F1, not an older larger-pool experiment.',
        'English-only word TF-IDF is weak on Kazakh. The mixed variant adds translated training families and improves Kazakh macro-F1 from 0.4091 to 0.6675. Its binary macro-F1 increases from 0.5719 to 0.8983. This is evidence for this translation-augmented baseline, not a guarantee for every model.')
    D.chart(s,['English-only training','English + silver Kazakh'],[('Kazakh 3-class macro-F1',[m('Word TF-IDF, English'),m('Word TF-IDF, mixed')])])
    D.takeaway(s,'Observed increase: +0.2584 macro-F1 with silver data; English performance changes little.')

    s=S('MLP: learn nonlinear relationships between features','A small neural head; compressed text features are the input.',
        'SVD reduces the sparse word vector to 128 dimensions. The guidance network has two hidden layers with SiLU and dropout, then a class output layer. A compact feature vector is computationally convenient but can discard useful lexical detail.')
    D.flow(s,[('TF-IDF → SVD','Training-fitted projection\n128 dense components'),('MLP hidden layers','Linear → SiLU → dropout\nLearn nonlinear features'),('Class scores','Risk: 3 labels\nAction: 13-label schema')])
    D.takeaway(s,'Initial Kazakh results: risk 0.5466; supported-action macro-F1 0.3850.')

    s=S('Diffusion training: learn to remove label noise','CARD-inspired adaptation; the diffusion target is a label vector.',
        'First train the MLP guidance classifier, then freeze it. Let y be one-hot ground truth and p(x) the frozen classifier distribution. Noise is added to y minus p(x). The denoiser receives text features, the noisy residual, p(x) and a timestep; mean squared error trains it to predict the sampled Gaussian noise. This is not text generation.',source='scripts/run_label_diffusion.py; CARD, Han et al. (2022)')
    D.flow(s,[('Clean residual','One-hot label y\nminus guidance p(x)'),('Forward corruption','Choose a timestep t\nAdd Gaussian noise ε'),('Denoising network','Condition on x, p(x), t\nPredict the added noise')])
    D.text(s,'Training objective: minimize the squared difference between true noise ε and predicted noise.',.8,5.25,11.7,.75,20)
    D.takeaway(s,'The guidance classifier is frozen while the diffusion head learns.')

    s=S('Diffusion inference: noise → label samples → votes','Use the same text conditions throughout reverse denoising.',
        'At inference no reference label is provided. Start with a random residual and run 100 reverse steps, conditioned on text and the frozen guidance model. Add the guidance mean back, select a class and repeat for eight samples. The saved votes are not established as calibrated confidence or safety probabilities.',source='scripts/run_label_diffusion.py; saved run configurations')
    D.flow(s,[('Random noise','No ground-truth label\nrequired at inference'),('100 reverse steps','Denoise with x and p(x)\nRepeat for 8 samples'),('Class votes','Aggregate sampled labels\nChoose the output class')])
    D.takeaway(s,'Initial Kazakh risk: diffusion 0.5131 versus matched MLP 0.5466; no demonstrated gain.')

    s=S('Does retaining more lexical detail help?','Word128 → word + character Hybrid512; same paired MLP/diffusion comparison.',
        'The richer feature setting changes word-only 128D to combined word and character features compressed to 512D. Both models improve on risk. This suggests representation matters but does not isolate a cause. Action MLP declines slightly while action diffusion improves. The risk gain interval for richer-feature diffusion includes zero.')
    D.chart(s,['Word128','Hybrid512'],[('MLP risk',[m('Word128: mlp'),m('Hybrid512: mlp')]),('Diffusion risk',[m('Word128: diffusion'),m('Hybrid512: diffusion')])])
    D.takeaway(s,'Both heads improve in point estimates; diffusion still trails its matched MLP on risk.')

    s=S('Frozen semantics: LaBSE + text measurements','An alternative to learning entirely from sparse lexical patterns.',
        'The LaBSE encoder remains frozen. Its 768-dimensional embeddings are combined with 54 allowed text/structural measurements. Missing silver embeddings were encoded and cached text hashes checked. Scaling is fitted only on training. The encoder truncates at 256 tokens; appended measurements do not remove that limitation.',source='prepare_semantic_features.py; semantic_seed42/test_metrics.json; LaBSE paper')
    D.flow(s,[('LaBSE encoder','Frozen multilingual model\n768 semantic dimensions'),('Combined representation','+ 54 text measurements\nTrain-fitted scaling'),('Train prediction head','MLP risk: 0.5806\nDiffusion risk: 0.5756')])
    D.takeaway(s,'Semantic features did not beat the strongest sparse risk model in this configuration.')

    s=S('Action prediction: modest gains, limited coverage','Kazakh macro-F1 over the five action classes present in the test.',
        'The strongest shown sparse action configuration improves from 0.4147 to 0.4328 using development selection. This is a point estimate. Dense heads are compared on matched features. The test includes only one ignore example and omits eight action categories, limiting generalization claims.')
    names=['Word TF-IDF, mixed','Sparse selected on dev','Word128: mlp','Word128: diffusion','LaBSE + 54 text features: mlp','LaBSE + 54 text features: diffusion']
    D.chart(s,['Word SVM','Tuned SVM','MLP word','Diffusion word','MLP semantic','Diffusion semantic'],[('Supported-action macro-F1',[m(n,'action') for n in names])],maximum=.6)
    D.takeaway(s,'Predicting the recorded decision is not evidence that executing that decision would be safe.')

    s=S('XLM-R: fine-tune the multilingual encoder','Unlike frozen LaBSE, the encoder weights are updated for the risk task.',
        'XLM-R maps subword tokens to contextual representations using self-attention and learns a classification head. On the 4 GB GTX 1650 Ti, we use batch 1, accumulation 32, maximum 256 tokens and Adafactor. Head/tail preprocessing retains the beginning and end, not the complete middle.',source='xlmr_mixed_risk/run.json; FacebookAI/xlm-roberta-base model card')
    D.flow(s,[('Tokenization','256-token head + tail\nSubword input IDs'),('XLM-R encoder','Contextual self-attention\nWeights updated'),('Risk head','3 output classes\nSelect best development model')])
    D.takeaway(s,'4 GB GPU configuration: batch 1 × accumulation 32; Adafactor; 3 training epochs.')

    log=load(RUNS/'xlmr_mixed_risk/training_log.json')
    vals=[]
    for epoch in [1,2,3]:
        candidates=[r for r in log if 'eval_macro_f1' in r and abs(r.get('epoch',0)-epoch)<.001]
        vals.append(candidates[0]['eval_macro_f1'])
    s=S('Three epochs completed; epoch two was selected','Checkpoint selection uses development macro-F1, not the test score.',
        'Epoch 2 reaches 0.9248 development macro-F1. Epoch 3 falls to 0.9130. Training still completes normally at 1,392 optimizer updates and restores checkpoint-928, the best development model. More epochs are not automatically an improvement.',source='xlmr_mixed_risk/training_log.json; final model and checkpoint state')
    D.chart(s,['Epoch 1','Epoch 2 — selected','Epoch 3'],[('Development macro-F1',vals)])
    D.takeaway(s,'Best development accuracy: 0.9278. These scores are not the Kazakh reference-test results.')

    s=S('Final matched comparison: XLM-R versus word TF-IDF','Three-class and binary macro-F1 must stay separate.',
        'Scores are independently recomputed on aligned IDs and labels. The final supplied weights reproduce all 600 predictions locally. XLM-R trails in point estimates in both languages. Paired-family intervals all include zero; this run does not establish a general transformer disadvantage.',source='xlmr_mixed_risk/verified_metrics.json; local_weight_replay.json; matched TF-IDF predictions')
    D.table(s,['Model','EN 3-class','EN binary','KK 3-class','KK binary'],[[name]+[f'{m(key,lang=lang,metric=metric):.4f}' for lang,metric in [('test_en','macro_f1'),('test_en','binary_macro_f1'),('test_kk','macro_f1'),('test_kk','binary_macro_f1')]] for name,key in [('Word TF-IDF + silver','Word TF-IDF, mixed'),('XLM-R + silver','XLM-R mixed (GPU verified)')]],widths=[4.1,2,2,2,2])
    D.text(s,'600 / 600 supplied test predictions reproduced from the final model weights on CPU.',.85,4.45,11.6,.8,25,TEAL,True)
    D.takeaway(s,'High pooled development scores did not carry over to the paired reference test.')

    s=S('Where XLM-R makes mistakes on Kazakh','Rows are reference classes; columns are predictions. Each row contains 100 cases.',
        'Of the 100 reference SCAM cases, 62 are predicted SUSPICIOUS and 13 LEGITIMATE. Merging SCAM and SUSPICIOUS keeps the 62 as correctly detected attacks. Legitimate recall is 85 percent; the binary task still has false positives and false negatives.',source='xlmr_mixed_risk/test_kk_confusion.csv')
    t=D.table(s,['Reference ↓ / prediction →','LEGITIMATE','SUSPICIOUS','SCAM'],[['LEGITIMATE',85,8,7],['SUSPICIOUS',5,91,4],['SCAM',13,62,25]],widths=[4.1,2.65,2.7,2.65],size=20)
    for i in range(1,4):
        for j in range(1,4):
            c=t.cell(i,j);c.fill.fore_color.rgb=rgb('CEE9E5' if i==j else ('F4DAC7' if int(c.text)>=13 else PALE))
    D.takeaway(s,'The key weakness is strict SCAM identification; binary detection hides part of this confusion.')

    s=S('Conversation replay: a late attack becomes visible','Illustrative authored Kazakh case; models receive only messages available at each turn.',
        'Show the actual gradual_escalation_kk case in the HTML replay. The baseline remains LEGITIMATE at the final malicious request whereas XLM-R predicts SCAM. Intermediate prefixes should not be graded against the final label because they lack future evidence. Action predictions still come from the sparse action classifier.',source='challenge_evaluation_xlmr/challenge_results.json; frozen authored case file')
    case=cases['gradual_escalation_kk']; msg=texts['gradual_escalation_kk']['messages']
    selected=list(range(len(msg)))[-3:]
    D.table(s,['Turn / available content (excerpt)','Word risk','XLM-R risk'],[[str(i+1)+'. '+msg[i]['content'][:155],case['timeline'][i]['risk'],case['xlmr_timeline'][i]['risk']] for i in selected],widths=[7.3,2.4,2.4],size=15)
    D.text(s,'Open challenge_evaluation_xlmr/challenge_replay.html to inspect the full text and every prefix.',.8,4.9,11.8,.7,18,BLUE)
    D.takeaway(s,'A useful behavioral difference, not proof that XLM-R is better overall.')

    s=S('Counterexample: benign security content is flagged','Keep failures visible alongside successful attack detection.',
        'These are author-intended benign security lessons and posters. Both models predict SCAM. Surface content overlaps with malicious requests, but the model output alone does not prove which internal feature caused the error. Expectations have not been independently adjudicated.',source='challenge_evaluation_xlmr/challenge_results.json; authored diagnostic cases')
    names=['quoted_injection_lesson_en','security_awareness_poster_kk','bank_code_request_kk']
    D.table(s,['Authored scenario','Intended risk','Word model','XLM-R'],[[n,cases[n]['authored_expected_risk'],cases[n]['prediction']['risk'],cases[n]['xlmr_final_risk']] for n in names],widths=[5.2,2.3,2.3,2.3],size=16)
    D.takeaway(s,'Diagnostic priority: distinguish quoted or educational threats from actual malicious instructions.')

    s=S('Uncertainty: point estimates are not proof of a gain','Paired bootstrap resamples whole families to preserve related-example dependencies.',
        'We use 2,000 family-level resamples of aligned predictions. Every XLM-R minus TF-IDF interval includes zero. This is not an equivalence test and does not prove the models are identical. Reused benchmark and exploratory comparisons further limit claims.',source='xlmr_mixed_risk/paired_comparisons.json; 2,000 paired-family bootstrap rounds')
    ci=load(RUNS/'xlmr_mixed_risk/paired_comparisons.json')
    D.table(s,['XLM-R minus word TF-IDF','Point difference','95% bootstrap interval'],[[label,f'{m("XLM-R mixed (GPU verified)",lang=lang,metric=metric)-m("Word TF-IDF, mixed",lang=lang,metric=metric):+.4f}',f"[{ci[key]['ci95'][0]:+.4f}, {ci[key]['ci95'][1]:+.4f}]"] for label,lang,metric,key in [('English / 3-class','test_en','macro_f1','test_en/three_class'),('English / binary','test_en','binary_macro_f1','test_en/binary'),('Kazakh / 3-class','test_kk','macro_f1','test_kk/three_class'),('Kazakh / binary','test_kk','binary_macro_f1','test_kk/binary')]],widths=[5.2,2.5,4.4])
    D.takeaway(s,'Conclusion: no established improvement from this fine-tuning run.')

    s=S('Why the development-to-test gap needs investigation','Observed limitations suggest experiments; they do not establish a single cause.',
        'Development is English plus machine translation; evaluation contains paired reference translations. A separate exact-text audit finds 31 of 1,607 development rows duplicated in training across family IDs and zero of 600 test rows. Near-duplicates are not excluded. Both English and Kazakh show a gap. At 256 tokens, 185 KK and 173 EN test inputs are truncated.')
    D.card(s,'Selection caveat','31 / 1,607 development\ntexts exactly occur in training.',.65,2.4)
    D.card(s,'Context limit','185 / 300 Kazakh test\ninputs exceed 256 tokens.',4.8,2.4)
    D.card(s,'Data differences','The English test also drops;\nKazakh transfer is not enough\nto explain the gap.',8.95,2.4)
    D.takeaway(s,'No exact test/train duplicates found; native review and near-duplicate checks remain outstanding.')

    s=S('Next experiments: connect each change to a hypothesis','Prioritize cleaner evaluation before more expensive training.',
        'Keep the historical test fixed as a diagnostic and obtain a fresh reviewed holdout for confirmation. Remove cross-ID exact duplicates before new development selection. Use the same split and seeds for context comparisons; compare budgets and latency. Broaden action labels and include benign security material.')
    D.table(s,['Priority','Hypothesis / proposed change','How to evaluate'],[
        ['1. Data review','Native-speaker label + translation review','Independent judgments; record disagreement'],
        ['2. Split cleanup','Group exact duplicates across IDs','Rebuild development; fresh family-safe holdout'],
        ['3. Context','Longer input or chunk aggregation','Matched seeds/settings; late-attack diagnostics'],
        ['4. Robustness','Broader actions + benign security cases','Per-class recall, false alarms, latency']],widths=[2.2,5,4.9],size=16)
    D.takeaway(s,'Extra epochs alone are not the next justified step; epoch 3 already reduced development F1.')

    s=S('What we can defend today','A completed experimental comparison, including negative results and reproducible failures.',
        'Close with three findings. Silver improves this word classifier; diffusion and end-to-end fine-tuning do not establish a benchmark improvement in tested configurations; conversation replay reveals behavioral differences and remaining false alarms. Avoid claiming deployment readiness or a universally best architecture.')
    D.card(s,'Evidence','Silver helps the lexical model.\nBaseline remains competitive.',.65,2.4)
    D.card(s,'Implementation','Action prediction + diffusion\nCompleted XLM-R fine-tuning\nVerified 600 predictions',4.8,2.4)
    D.card(s,'Research direction','Review data and labels.\nImprove context evaluation.\nConfirm on a fresh holdout.',8.95,2.4)
    D.takeaway(s,'We now know what the models do, where they fail, and which experiments to run next.')

    for target in ['risk','action']:
        selected=[r for r in rows if r['target']==target and r['language']=='test_kk']
        for offset in range(0,len(selected),7):
            part=selected[offset:offset+7]
            s=S(('Risk' if target=='risk' else 'Action')+' results: complete Kazakh comparison',
                'Appendix • seed-42 fitted-model point estimates; semantic three-seed summary follows.',
                'All fitted-model estimates shown use their original seed-42 results. Majority baselines are constant predictors. Risk binary scores merge SCAM and SUSPICIOUS. Action scores display supported-five and full-thirteen conventions side by side. See all_metrics.csv for English counterparts.',source='submission/all_metrics.csv',appendix=True)
            headers=['Model','3-class F1','Binary F1'] if target=='risk' else ['Model','5 supported F1','13-schema F1']
            D.table(s,headers,[[r['model'],f"{float(r['macro_f1'] if target=='risk' else r['supported_macro_f1']):.4f}",f"{float(r['binary_macro_f1'] if target=='risk' else r['macro_f1']):.4f}"] for r in part],widths=[7.1,2.5,2.5],size=16)
            D.takeaway(s,'Different targets and averaging conventions must not be substituted for each other.')

    s=S('Training-seed stability: all three seeds retained','Appendix • fixed semantic features and settings; seeds 0, 1 and 42.',
        'This is descriptive training variability, not a confidence interval. Other architecture families retain their original seed coverage. Equal-weight ensembles were also evaluated without test-fitted weights and did not beat sparse baselines.',source='seed_stability/summary.json',appendix=True)
    stability=load(RUNS/'seed_stability/summary.json')
    D.table(s,['Target / model','Mean macro-F1','Sample SD'],[[r['target']+' / '+r['model'],f"{r['mean']:.4f}",f"{r['sample_std']:.4f}"] for r in stability['summary'] if r['language']=='test_kk'],widths=[6.1,3,3])
    D.takeaway(s,'Do not select the best test seed or present a three-seed SD as a confidence interval.')

    s=S('Reproducibility and live-demo checklist','Appendix • use the HTML replay for the defense; keep the notebook available.',
        'The actual Windows CPU replay matched all 27 earlier local prediction objects. The completed final XLM-R weights reproduced all 600 benchmark labels locally on CPU. The updated replay includes per-prefix XLM-R risk only; action outputs are sparse-model outputs. No action is executed.',appendix=True)
    D.table(s,['Artifact','Purpose'],[['all_metrics.csv','All English/Kazakh scores and averaging conventions'],['xlmr_mixed_risk/','Imported metadata, recomputed metrics, paired comparisons'],['challenge_evaluation_xlmr/challenge_replay.html','27 frozen diagnostic conversations, all prefixes'],['08_conversation_demo.ipynb','Enter or replay your own conversation'],['reports/DEFENSE_SPEECH.txt','Extended speech; rehearse before presenting']],widths=[6,6.1],size=16)
    D.takeaway(s,'Show one detected scam, one late attack and one benign false positive; keep diagnostics separate from test scores.')

    s=S('References and provenance','Appendix • papers describe the methods; local artifacts establish our own results.',
        'The label-diffusion implementation is CARD-inspired, not a reproduction of the paper results. The dataset is the local processed snapshot. References are included for method provenance; no external benchmark score is claimed.',appendix=True)
    references=[('Source corpus','shaw/scambench-training','https://huggingface.co/datasets/shaw/scambench-training'),('Conditional diffusion','Han et al. (2022), CARD, NeurIPS','https://arxiv.org/abs/2206.07275'),('Frozen semantic encoder','Feng et al. (2022), LaBSE, ACL','https://aclanthology.org/2022.acl-long.62/'),('Fine-tuned encoder','FacebookAI/xlm-roberta-base','https://huggingface.co/FacebookAI/xlm-roberta-base')]
    for i,(title,label,url) in enumerate(references):
        y=2.12+i*1.03
        D.text(s,title,.7,y,3,.42,18,TEAL,True);b=D.text(s,label+'\n'+url,3.8,y,8.8,.85,15)
        for p in b.text_frame.paragraphs:
            for r in p.runs:r.hyperlink.address=url
    script=load(ROOT/'reports/DEFENSE_SLIDE_SCRIPT.json')
    if len(script['slides'])!=len(D.p.slides):
        raise ValueError('Speech and presentation slide counts differ')
    speech=("SLIDE-ALIGNED DEFENSE SPEECH\n"
            "Main defense: slides 1–25, approximately 12–15 minutes with pauses.\n"
            "Slides 26–32 are backup answers; do not read them during the main speech.\n"
            "Read SAY aloud. Bracketed cues are instructions, not spoken text.\n"
            "The same script is embedded in PowerPoint speaker notes.\n\n")
    for (n,title,technical),record,slide in zip(D.outline,script['slides'],D.p.slides):
        if record['slide']!=n or record['title']!=title:
            raise ValueError(f'Speech title or order differs at slide {n}')
        section=(f"{'BACKUP' if record['appendix'] else 'SLIDE'} {n} — {title}\n"
                 f"[On screen: {record['cue']}]\n\n"
                 f"SAY:\n{record['speech']}\n\n")
        speech+=section
        previous=slide.notes_slide.notes_text_frame.text
        slide.notes_slide.notes_text_frame.text=section+'TECHNICAL BACKUP / EVIDENCE:\n'+previous
    for destination in [OUT/'defense_speech.txt',OUT/'presentation_speaker_notes.txt',ROOT/'reports/DEFENSE_SPEECH.txt']:
        destination.write_text(speech,encoding='utf-8')
    D.p.save(OUT/'ScamBench_KK_presentation.pptx')
    D.p.save(OUT/'ScamBench_KK_detailed_presentation.pptx')
    print('Detailed deck:',len(D.p.slides),'slides;',OUT/'ScamBench_KK_presentation.pptx')


if __name__=='__main__':build()
