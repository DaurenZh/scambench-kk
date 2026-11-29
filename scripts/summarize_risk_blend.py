"""Verify real score exports and summarize the already-frozen blend evaluation."""
import argparse
import csv
import hashlib
import html
import json
import pathlib

import numpy as np
from combine_risk_models import softmax
from import_gpu_results import align_predictions
from summarize_deadline_results import paired_family_bootstrap
from train_transformer import read,write


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--xlmr-scores',type=pathlib.Path,required=True)
 args=p.parse_args()
 root=pathlib.Path('data/experiments/round2_2026-11-24');out=root/'ensemble'
 selection=load(out/'selection.json');metrics=load(out/'test_metrics.json')
 exported=load(args.xlmr_scores);svm=load(out/'tfidf_scores.json')
 weight=selection['selected']['xlmr_weight']
 assert len(exported['model_weights_sha256'])==64
 tables=[];intervals={};confusions={};changes={}
 for lang in ['test_en','test_kk']:
  reference=read('data/gpu_round2_clean',lang)
  xp=align_predictions(load(root/'xlmr_A_verified'/f'{lang}_predictions.json'),reference)
  sp=align_predictions(load(root/'risk_tfidf'/f'word_mixed_{lang}_predictions.json'),reference)
  bp=align_predictions(load(out/f'{lang}_predictions.json'),reference)
  for artifact,expected in [(exported,xp),(svm,sp)]:
   index={r['id']:r for r in artifact['partitions'][lang]}
   scores=softmax([index[r['id']]['logits'] for r in reference])
   assert scores.argmax(1).tolist()==[r['predicted'] for r in expected], 'Score export differs from saved standalone model predictions'
  for model,result in metrics[lang].items():
   tables.append(dict(language=lang,model=model,macro_f1=result['macro_f1'],binary_macro_f1=result['binary_macro_f1'],
       accuracy=result['accuracy'],scam_recall=result['per_class']['SCAM']['recall'],legitimate_recall=result['per_class']['LEGITIMATE']['recall']))
  matrix=[[0]*3 for _ in range(3)]
  for r in bp:matrix[r['label']][r['predicted']]+=1
  confusions[lang]=matrix
  for name,other in [('tfidf',sp),('xlmr',xp)]:
   changes[lang+'/'+name]=dict(fixes=sum(b['predicted']==b['label'] and a['predicted']!=a['label'] for a,b in zip(other,bp)),
       regressions=sum(b['predicted']!=b['label'] and a['predicted']==a['label'] for a,b in zip(other,bp)))
   for binary in [False,True]:
    f=(lambda v:int(v!=0)) if binary else (lambda v:v)
    combined=[dict(family=b['family'],label=f(b['label']),mlp=f(a['predicted']),diffusion=f(b['predicted'])) for a,b in zip(other,bp)]
    interval=paired_family_bootstrap(combined,2 if binary else 3);interval['contrast']='Blend minus '+name
    intervals[lang+'/'+name+('/binary' if binary else '/three_class')]=interval
 report=dict(status='Real exported logits verified against all saved test predictions; selection fixed on development only.',
   scores_sha256=hashlib.sha256(args.xlmr_scores.read_bytes()).hexdigest(),weight=weight,
   model_weights_sha256=exported['model_weights_sha256'],metrics=tables,intervals=intervals,
   blend_confusion_matrices=confusions,changes=changes,
   limitations=['Single seed; reused historical benchmark.','Softmax-normalized SVM margins and transformer logits are not calibrated probabilities.',
                'Selected for silver-KK three-class development macro-F1; binary scores are secondary reporting, not another weight-selection objective.'])
 write(out/'verified_comparison.json',report)
 with (out/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(tables[0]));w.writeheader();w.writerows(tables)
 text=f'FROZEN TF-IDF / XLM-R BLEND\n\nDevelopment-selected weights: TF-IDF {1-weight:.0%}, XLM-R {weight:.0%}.\nSilver-KK development macro-F1: {selection["selected"]["kk_macro_f1"]:.4f}.\n\n'
 for r in tables:text+=f'{r["language"]} | {r["model"]} | macro-F1 {r["macro_f1"]:.4f} | binary {r["binary_macro_f1"]:.4f} | SCAM recall {r["scam_recall"]:.2f}\n'
 text+='\nPAIRED FAMILY-BOOTSTRAP INTERVALS (2,000 rounds; blend minus standalone model)\n'
 for n,r in intervals.items():text+=f'{n}: [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}]\n'
 text+='\nINTERPRETATION\nThe selected blend does not improve the three-class point estimate over TF-IDF in either language. Do not search test weights to reverse this outcome. Inspect binary trade-offs and retain the standalone models. Development-selection gains did not establish a generalization improvement.\n\nLIMITATIONS\n'+'\n'.join(report['limitations'])
 (out/'RESULT_REVIEW.txt').write_text(text)
 (out/'RESULT_REVIEW.html').write_text('<!doctype html><meta charset="utf-8"><title>Frozen blend evaluation</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>')
 print(text)


if __name__=='__main__':main()
