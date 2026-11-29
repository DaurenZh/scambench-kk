"""Fixed word-SVM/XLM-R score blend; select weight only on development data."""
import argparse
import hashlib
import json
import pathlib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from train_transformer import CLASSES,read,write,score

NAMES=['dev_en','dev_silver','test_en','test_kk']


def softmax(x):
 x=np.asarray(x,dtype=float)
 if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all():raise ValueError('Expected finite N×3 class scores')
 e=np.exp(x-x.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)


def select_weight(y_en,y_kk,svm_en,svm_kk,xlm_en,xlm_kk):
 search=[]
 for a in np.linspace(0,1,11):
  en=((1-a)*svm_en+a*xlm_en).argmax(1).tolist()
  kk=((1-a)*svm_kk+a*xlm_kk).argmax(1).tolist()
  search.append(dict(xlmr_weight=float(a),kk_macro_f1=score(y_kk,kk)['macro_f1'],
                     pooled_macro_f1=score(y_en+y_kk,en+kk)['macro_f1']))
 # Fixed tie-break prefers lower XLM-R weight after KK and pooled dev scores.
 best=max(search,key=lambda r:(r['kk_macro_f1'],r['pooled_macro_f1'],-r['xlmr_weight']))
 return best,search


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('command',choices=['prepare','combine'])
 p.add_argument('--data',type=pathlib.Path,default=pathlib.Path('data/gpu_round2_clean'))
 p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('data/experiments/round2_2026-11-24/ensemble'))
 p.add_argument('--xlmr-scores',type=pathlib.Path)
 args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
 digest=hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest()
 if args.command=='prepare':
  path=args.output/'tfidf_scores.json'
  if path.exists():raise ValueError('TF-IDF scores already prepared')
  training=read(args.data,'train_en')+read(args.data,'train_silver')
  vec=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=200000,sublinear_tf=True)
  model=LinearSVC(C=1,random_state=0)
  model.fit(vec.fit_transform([r['text'] for r in training]),[r['label'] for r in training])
  assert model.classes_.tolist()==[0,1,2]
  out=dict(manifest_sha256=digest,classes=CLASSES,partitions={})
  for name in NAMES:
   rows=read(args.data,name);margins=model.decision_function(vec.transform([r['text'] for r in rows]))
   out['partitions'][name]=[dict(id=r['id'],family=r['family'],label=r['label'],logits=v.tolist()) for r,v in zip(rows,margins)]
  write(path,out);print('Prepared:',path);return
 if args.xlmr_scores is None:p.error('--xlmr-scores is required for combine')
 if (args.output/'selection.json').exists():raise ValueError('Selection already frozen; choose a new output folder')
 svm=json.loads((args.output/'tfidf_scores.json').read_text());xlm=json.loads(args.xlmr_scores.read_text(encoding='utf-8-sig'))
 for artifact in [svm,xlm]:
  if artifact['manifest_sha256']!=digest or artifact['classes']!=CLASSES:raise ValueError('Wrong bundle/class mapping')
 def aligned(artifact,name):
  expected=read(args.data,name);rows=artifact['partitions'][name]
  index={r['id']:r for r in rows}
  if len(index)!=len(rows) or set(index)!={r['id'] for r in expected}:raise ValueError('Wrong or duplicate prediction IDs')
  for r in expected:
   if index[r['id']]['label']!=r['label'] or index[r['id']]['family']!=r['family']:raise ValueError('Label/family mismatch')
  return softmax([index[r['id']]['logits'] for r in expected])
 # Before selection: access ONLY the two development partitions.
 sp={n:aligned(svm,n) for n in NAMES[:2]};xp={n:aligned(xlm,n) for n in NAMES[:2]}
 y={n:[r['label'] for r in read(args.data,n)] for n in NAMES[:2]}
 best,search=select_weight(y['dev_en'],y['dev_silver'],sp['dev_en'],sp['dev_silver'],xp['dev_en'],xp['dev_silver'])
 write(args.output/'selection.json',dict(selected=best,search=search,manifest_sha256=digest,
       rule='11 fixed weights; silver-KK dev macro-F1, pooled tie-break, then lower XLM-R weight. No test selection.',
       score_transform='Softmax at fixed temperature 1 on each model. These are normalized scores, not calibrated probabilities.',
       model_weights_sha256=xlm['model_weights_sha256']))
 # Only after freezing the weight: align and evaluate the paired historical test.
 results={};a=best['xlmr_weight']
 for name in NAMES[2:]:
  rows=read(args.data,name);s=aligned(svm,name);x=aligned(xlm,name)
  pred=((1-a)*s+a*x).argmax(1).tolist()
  results[name]={k:score([r['label'] for r in rows],v.argmax(1).tolist()) for k,v in [('tfidf',s),('xlmr',x)]}
  results[name]['blend']=score([r['label'] for r in rows],pred)
  write(args.output/(name+'_predictions.json'),[dict(id=r['id'],family=r['family'],label=r['label'],predicted=p) for r,p in zip(rows,pred)])
 write(args.output/'test_metrics.json',results)
 print('Selected on development:',best)
 for name,r in results.items():print(name,{k:round(v['macro_f1'],4) for k,v in r.items()})


if __name__=='__main__':main()
