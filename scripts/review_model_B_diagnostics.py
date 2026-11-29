"""Verify B score/replay artifacts and compare frozen authored cases across models."""
import argparse
import csv
import hashlib
import html
import json
import pathlib

import numpy as np
from train_transformer import CLASSES,read,write
from import_gpu_results import align_predictions

ROOT=pathlib.Path('data/experiments/round2_2026-11-24')
OLD=pathlib.Path('data/experiments/deadline_2026-11-23/challenge_evaluation_xlmr/challenge_results.json')


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--source',type=pathlib.Path,default=pathlib.Path('round2_B_diagnostics_results'))
 p.add_argument('--output',type=pathlib.Path,default=ROOT/'model_B_diagnostics')
 args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
 casepath=pathlib.Path('data/round2_B_diagnostics/synthetic_conversations.json')
 cases=load(casepath)['cases'];new=load(args.source/'round2_B_conversation_results.json')
 scores=load(args.source/'round2_B_xlmr_scores.json');old=load(OLD)
 run=load(args.source/'model_metadata/run.json');summary=load(args.source/'model_metadata/training_summary.json')
 assert run==load(ROOT/'xlmr_B_verified/run.json')
 assert summary==load(ROOT/'xlmr_B_verified/training_summary.json')
 assert new['cases_sha256']==hashlib.sha256(casepath.read_bytes()).hexdigest()
 manifest_digest=hashlib.sha256(pathlib.Path('data/gpu_round2_expanded/manifest.json').read_bytes()).hexdigest()
 assert new['manifest_sha256']==scores['manifest_sha256']==manifest_digest
 assert new['model_weights_sha256']==scores['model_weights_sha256'] and len(new['model_weights_sha256'])==64
 assert new['best_model_checkpoint']==scores['best_model_checkpoint']==summary['best_model_checkpoint']
 assert scores['classes']==CLASSES
 partitions={}
 for name in ['dev_en','dev_silver','test_en','test_kk']:
  reference=read('data/gpu_round2_expanded',name);rows=scores['partitions'][name]
  assert len(rows)==len(reference) and len({r['id'] for r in rows})==len(rows)
  idx={r['id']:r for r in rows};assert set(idx)=={r['id'] for r in reference}
  for r in reference:
   assert (idx[r['id']]['label'],idx[r['id']]['family'])==(r['label'],r['family'])
   v=np.asarray(idx[r['id']]['logits']);assert v.shape==(3,) and np.isfinite(v).all()
  if name.startswith('test_'):
   saved=align_predictions(load(ROOT/'xlmr_B_verified'/(name+'_predictions.json')),reference)
   assert [int(np.argmax(idx[r['id']]['logits'])) for r in reference]==[r['predicted'] for r in saved]
  partitions[name]=len(reference)
 old_index={r['id']:r for r in old['results']};new_index={r['id']:r for r in new['results']}
 assert len(new['results'])==len(cases)==27 and set(new_index)=={r['id'] for r in cases}
 rows=[];cards=[];fixes=[];regressions=[]
 for case in cases:
  b=new_index[case['id']];a=old_index[case['id']]
  assert (b['family'],b['language'],b['authored_expected_risk'])==(case['family'],case['language'],case['expected_risk'])
  assert len(b['timeline'])==len(case['messages'])
  turns=[]
  for i,(message,turn) in enumerate(zip(case['messages'],b['timeline'])):
   assert turn['turn']==i+1 and turn['risk']==CLASSES[int(np.argmax(turn['logits']))]
   assert len(turn['logits'])==3 and np.isfinite(turn['logits']).all()
   previous=a['xlmr_timeline'][i]['risk'];word=a['timeline'][i]['risk']
   turns.append('<p><b>Turn '+str(i+1)+'</b> | original word: '+html.escape(word)+' | original XLM-R: '+html.escape(previous)+' | B: '+html.escape(turn['risk'])+'</p><pre>'+html.escape(message['content'])+'</pre>')
  assert b['final_risk']==b['timeline'][-1]['risk']
  expected=case['expected_risk'];before=a['xlmr_final_risk'];after=b['final_risk']
  if before!=expected and after==expected:fixes.append(case['id'])
  if before==expected and after!=expected:regressions.append(case['id'])
  rows.append(dict(id=case['id'],language=case['language'],authored_risk=expected,
      original_word=a['prediction']['risk'],original_xlmr=before,model_B=after))
  cards.append('<details><summary>'+html.escape(case['id'])+' | authored: '+html.escape(expected)+' | old XLM-R: '+html.escape(before)+' | B: '+html.escape(after)+'</summary>'+''.join(turns)+'</details>')
 counts={}
 for name in ['original_word','original_xlmr','model_B']:
  counts[name]=dict(author_risk_matches=sum(r[name]==r['authored_risk'] for r in rows),
       author_binary_matches=sum((r[name]=='LEGITIMATE')==(r['authored_risk']=='LEGITIMATE') for r in rows))
 report=dict(status='Verified frozen-case identity, metadata, all prefix logits, and all 600 saved B benchmark labels.',
      model_weights_sha256=new['model_weights_sha256'],cases_sha256=new['cases_sha256'],partitions=partitions,
      cases=27,counts=counts,fixes_vs_original_xlmr=fixes,regressions_vs_original_xlmr=regressions,
      limits=['Authored expectations, not independently validated gold. Language pairs and variants are dependent.',
              'Reference XLM-R is the ORIGINAL three-epoch-budget run, not Round 2 A, which lacks a replay here.',
              'The word reference is the original mixed baseline, not the expanded-data TF-IDF model.',
              'Prefix predictions are shown for inspection, not graded against future final-case labels.',
              'Only B risk is evaluated. No action fine-tuning or execution is claimed.',
              'Weights stay on Windows; these checks establish score/prediction consistency without local weight replay.'])
 write(args.output/'verification.json',report)
 with (args.output/'comparison.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 intro='''<!doctype html><meta charset="utf-8"><title>Model B diagnostic comparison</title><style>body{font:16px/1.6 system-ui;max-width:1150px;margin:36px auto;padding:20px}details{padding:14px;border:1px solid #ccd4df;border-radius:8px;margin:12px 0}pre{white-space:pre-wrap;font:inherit}summary{cursor:pointer;font-weight:600}</style><h1>Frozen conversation comparison</h1><p>Original word baseline, original three-epoch-budget XLM-R, and expanded-data model B. These 27 authored cases are dependent diagnostics with unreviewed expected labels, not a new benchmark. Only conversation contents available at each prefix are input. Outputs are risk labels; no actions are executed.</p>'''
 table='<table><tr><th>Model</th><th>Author risk matches</th><th>Author binary matches</th></tr>'+''.join('<tr><td>'+n+'</td><td>'+str(v['author_risk_matches'])+'/27</td><td>'+str(v['author_binary_matches'])+'/27</td></tr>' for n,v in counts.items())+'</table>'
 (args.output/'comparison_replay.html').write_text(intro+table+''.join(cards))
 text='MODEL B — FROZEN CONVERSATION DIAGNOSTICS\n\n'+json.dumps(report,indent=2)
 (args.output/'RESULT_REVIEW.txt').write_text(text)
 print(json.dumps(report,indent=2))


if __name__=='__main__':main()
