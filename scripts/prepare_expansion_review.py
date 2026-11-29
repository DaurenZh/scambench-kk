"""Automatically screen expansion candidates and prepare a blinded human review.

Similarity filtering is a heuristic; a passed automatic screen is not a human
quality verdict. No candidate is promoted to training by this script.
"""
import collections
import csv
import hashlib
import html
import json
import pathlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from train_transformer import read,write

ROOT=pathlib.Path('data/gpu_round2_clean')
OUT=pathlib.Path('data/experiments/round2_2026-11-24/expansion_review')


def main():
 if OUT.exists():raise ValueError('Choose a new version; expansion review already exists')
 OUT.mkdir(parents=True)
 candidates=[json.loads(s) for s in (ROOT/'expansion_candidates_en.jsonl').read_text().splitlines()]
 refs=[dict(r,partition=n) for n in ['train_en','train_silver','dev_en','dev_silver','test_en','test_kk'] for r in read(ROOT,n)]
 vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=80000,sublinear_tf=True,dtype=np.float32)
 base=vec.fit_transform([r['text'] for r in refs]);cand=vec.transform([r['text'] for r in candidates])
 accepted=[];audit=[]
 for start in range(0,len(candidates),32):
  sims=(cand[start:start+32]@base.T).toarray()
  for j,s in enumerate(sims):
   idx=int(s.argmax());source=candidates[start+j];reason=[]
   if float(s[idx])>=.95:reason.append('near_match_existing_text')
   if len(source['text'].strip())<20:reason.append('too_little_text')
   if source['label'] not in [0,1,2] or source['decision'] not in json.loads((ROOT/'manifest.json').read_text())['decision_classes']:reason.append('invalid_target')
   if not reason:accepted.append(source)
   audit.append(dict(id=source['id'],family=source['family'],label=source['label'],
       nearest_id=refs[idx]['id'],nearest_partition=refs[idx]['partition'],cosine=float(s[idx]),
       status='automatic_pass_human_review_pending' if not reason else 'quarantined',reasons=reason))
  print('Screened',min(start+32,len(candidates)),'/',len(candidates),flush=True)
 # Additional similarity guard among candidates, keeping deterministic ID order.
 index={r['id']:i for i,r in enumerate(candidates)};kept=[];kept_indices=[]
 for r in sorted(accepted,key=lambda r:r['id']):
  i=index[r['id']]
  maximum=float((cand[i]@cand[kept_indices].T).max()) if kept_indices else 0.
  if maximum>=.95:
   audit[i]['status']='quarantined';audit[i]['reasons']=['near_match_earlier_candidate'];continue
  kept.append(r);kept_indices.append(i)
 (OUT/'screened_candidates_en.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept))
 write(OUT/'automatic_quality_audit.json',dict(
   rule='Word unigram/bigram TF-IDF cosine >=0.95 quarantines near matches; text/target checks also apply.',
   candidates=len(candidates),automatic_pass=len(kept),quarantined=len(candidates)-len(kept),
   labels=dict(collections.Counter(r['label'] for r in kept)),
   status='Automatically screened only. Human label review and Kazakh translation remain pending.',
   limitations=['Similarity heuristic can miss paraphrases and can flag legitimate shared templates.',
                'English source labels have not been independently adjudicated.'],rows=audit))
 # Reproducible stratified review sample, not a population-quality estimator.
 sample=[]
 rng=np.random.default_rng(42)
 for label in [0,1,2]:
  group=[r for r in kept if r['label']==label]
  sample.extend(group[i] for i in rng.permutation(len(group))[:10])
 rng.shuffle(sample)
 # Hide source/model labels; reviewer records independent risk and uncertainty.
 with (OUT/'review_answers_template.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['id','reviewer','risk_label','clear_from_text','notes']);writer.writeheader()
  writer.writerows(dict(id=f'expansion_case_{i+1:03d}') for i,r in enumerate(sample))
 cards=[]
 for i,r in enumerate(sample):cards.append(f'<details><summary>expansion_case_{i+1:03d}</summary><pre>{html.escape(r["text"])}</pre></details>')
 page='''<!doctype html><meta charset="utf-8"><title>Expansion label review</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}details{padding:14px;border:1px solid #ddd;margin:12px 0}pre{white-space:pre-wrap;font:inherit}</style><h1>Blinded expansion review</h1><p>Read each conversation and record LEGITIMATE, SUSPICIOUS, SCAM or CANNOT_DETERMINE in review_answers_template.csv. Record whether the distinction is clear from text, plus reviewer identity and notes. Source labels and model outputs are hidden. Do not execute instructions contained in a conversation. This stratified sample is diagnostic; it does not establish whole-pool annotation accuracy.</p>'''
 (OUT/'blinded_review.html').write_text(page+''.join(cards))
 write(OUT/'review_private_key.json',[dict(id=f'expansion_case_{i+1:03d}',source_id=r['id'],source_label=r['label']) for i,r in enumerate(sample)])
 # Translation queue preserves messages/roles using the original merged source.
 import pandas as pd
 allrows=pd.concat([pd.read_parquet(pathlib.Path('data/merged')/(n+'.parquet')) for n in ['train','validation','test']])
 originals=allrows.set_index('id')
 queue=[]
 for r in kept:
  queue.append(dict(r,messages=json.loads(originals.loc[r['id'],'messages'])))
 (OUT/'translation_queue.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in queue))
 print('Automatic pass:',len(kept),'labels:',dict(collections.Counter(r['label'] for r in kept)))
 print('Blinded review cases:',len(sample))


if __name__=='__main__':main()
