"""Verify experiment B selection and compare expansion against A and matched SVMs."""
import csv
import html
import json
import pathlib

from import_gpu_results import align_predictions
from summarize_deadline_results import paired_family_bootstrap
from train_transformer import read,write

ROOT=pathlib.Path('data/experiments/round2_2026-11-24')
OUT=ROOT/'xlmr_B_verified'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
 assert load(OUT/'verification.json')['status']=='verified completed run; metrics recomputed'
 data=pathlib.Path('data/gpu_round2_expanded');incoming=pathlib.Path('data/imports/round2_B_results')
 assert (incoming/'manifest.json').read_bytes()==(data/'manifest.json').read_bytes()
 assert load(incoming/'cleaning_audit.json')==load(data/'cleaning_audit.json')
 manifest=load(data/'manifest.json');run=load(OUT/'run.json');a_run=load(ROOT/'xlmr_A_verified/run.json')
 for key in ['seed','model','model_revision','max_length','batch_size','accumulation','epochs','optimizer','save_steps','eval_strategy','early_stopping_patience','packages']:
  assert run[key]==a_run[key],('A/B setting differs',key)
 for name in ['dev_en','dev_silver','test_en','test_kk']:
  assert manifest['sha256'][name+'.jsonl']==load(pathlib.Path('data/gpu_round2_clean/manifest.json'))['sha256'][name+'.jsonl']
 summary=load(OUT/'training_summary.json');seen=set();evals=[]
 for r in load(OUT/'training_log.json'):
  if 'eval_macro_f1' in r and r['step'] not in seen:seen.add(r['step']);evals.append(r)
 best=max(evals,key=lambda r:r['eval_macro_f1'])
 assert abs(best['eval_macro_f1']-summary['best_metric'])<1e-10
 assert summary['best_model_checkpoint'].replace('\\','/').endswith('/checkpoint-'+str(best['step']))
 assert abs(load(OUT/'validation_metrics.json')['eval_macro_f1']-summary['best_metric'])<1e-10
 report=dict(training=summary,selected_epoch=best['epoch'],evaluations=evals,
     expansion=manifest['expansion'],metrics=[],comparisons={},changes={},
     limitations=['One seed and a historical benchmark reused throughout development.',
                  'Expansion combines additional source families with machine-translated Kazakh; effects of English and silver additions are not isolated.',
                  'Same A/B hyperparameters and package versions verified. Added data changes optimizer updates and the budget-based learning-rate schedule.',
                  'Automatic translation checks are not independent semantic/label review.',
                  'No B weights supplied: verification covers data, logs and prediction arithmetic, not local weight replay.'])
 configurations=[('XLM-R B',OUT/'verified_metrics.json',OUT,None),
                 ('XLM-R A',ROOT/'xlmr_A_verified/verified_metrics.json',ROOT/'xlmr_A_verified',None),
                 ('Expanded word TF-IDF',ROOT/'risk_tfidf_expanded/baselines.json',ROOT/'risk_tfidf_expanded','word_mixed'),
                 ('Clean word TF-IDF',ROOT/'risk_tfidf/baselines.json',ROOT/'risk_tfidf','word_mixed')]
 for lang in ['test_en','test_kk']:
  reference=read(data,lang);models={}
  for name,metric_path,folder,key in configurations:
   m=load(metric_path);m=(m[key] if key else m)[lang]
   rows=align_predictions(load(folder/(('word_mixed_' if key else '')+lang+'_predictions.json')),reference)
   models[name]=rows
   report['metrics'].append(dict(language=lang,model=name,macro_f1=m['macro_f1'],binary_macro_f1=m['binary_macro_f1'],
       accuracy=m['accuracy'],scam_recall=m['per_class']['SCAM']['recall']))
  new=models['XLM-R B']
  for name,old in models.items():
   if name=='XLM-R B':continue
   report['changes'][lang+'/'+name]=dict(fixed=sum(a['predicted']!=a['label'] and b['predicted']==b['label'] for a,b in zip(old,new)),
      regressed=sum(a['predicted']==a['label'] and b['predicted']!=b['label'] for a,b in zip(old,new)))
   for binary in [False,True]:
    f=(lambda v:int(v!=0)) if binary else (lambda v:v)
    rows=[dict(family=b['family'],label=f(b['label']),mlp=f(a['predicted']),diffusion=f(b['predicted'])) for a,b in zip(old,new)]
    r=paired_family_bootstrap(rows,2 if binary else 3);r['contrast']='XLM-R B minus '+name
    report['comparisons'][lang+'/'+name+('/binary' if binary else '/three_class')]=r
 write(OUT/'round2_B_comparison.json',report)
 with (OUT/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(report['metrics'][0]));w.writeheader();w.writerows(report['metrics'])
 text=f'ROUND 2 B — VERIFIED EXPANSION EXPERIMENT\n\nSelected epoch: {best["epoch"]:.4f} (approximately {best["epoch"]:.0f}); checkpoint-{best["step"]}.\nStopped epoch: {summary["actual_epoch"]:.4f}; maximum budget 8.\nBest development macro-F1: {summary["best_metric"]:.4f}.\n\n'
 for r in report['metrics']:text+=f'{r["language"]} | {r["model"]} | macro-F1 {r["macro_f1"]:.4f} | binary {r["binary_macro_f1"]:.4f} | SCAM recall {r["scam_recall"]:.2f}\n'
 text+='\nPAIRED FAMILY-BOOTSTRAP INTERVALS (2,000 rounds, B minus comparison)\n'
 for name,r in report['comparisons'].items():text+=f'{name}: [{r["ci95"][0]:+.4f}, {r["ci95"][1]:+.4f}]\n'
 text+='\nINTERPRETATION\nThe Kazakh three-class gain over A is +0.0807, with paired-family 95% interval [+0.0345, +0.1266]. This supports an improvement for these runs on the historical test, not a universal or multi-seed result. The expanded TF-IDF baseline also increases in point estimate (0.6675 to 0.7051). B exceeds that matched baseline by 0.0123, but its interval includes zero, so Kazakh superiority over expanded TF-IDF is not established. English B versus expanded TF-IDF has a positive three-class interval. Binary results do not improve over A.\n\nKAZAKH ERROR CHANGES\nA SCAM row: 8 LEGITIMATE / 69 SUSPICIOUS / 23 SCAM.\nB SCAM row: 10 LEGITIMATE / 47 SUSPICIOUS / 43 SCAM.\nB improves strict SCAM identification, while merged attacks missed as legitimate increase from 16 to 19 of 200. Legitimate false alarms decrease from 8 to 7 of 100.\n\nLIMITATIONS\n'+'\n'.join(report['limitations'])
 (OUT/'RESULT_REVIEW.txt').write_text(text)
 (OUT/'RESULT_REVIEW.html').write_text('<!doctype html><meta charset="utf-8"><title>Experiment B results</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:40px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>')
 print(text)


if __name__=='__main__':main()
