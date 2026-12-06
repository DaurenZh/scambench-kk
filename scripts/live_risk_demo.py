"""Local live-input risk demo with visible preprocessing and measured timing.

XLM-R uses the completed local checkpoint. TF-IDF is an explicitly named CPU
fallback. Scores are uncalibrated; no actions or network requests are executed.
"""
import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import platform
import time

import numpy as np
from portable_text_model import flatten
from train_transformer import CLASSES,EncodedRows,aggregate_logits,input_text,read,write

BENCHMARK_INPUTS=[('English short','Explain how I can check an invoice safely before paying.'),
 ('Kazakh short','Құпия сөзімді ешкімге жібермей, тіркелгімді қалай қорғай аламын?'),
 ('English longer',('Please organize these public meeting notes. '*35)+'Ask the account owner to verify the request through an official channel.')]


def normalized_scores(values):
 x=np.asarray(values,dtype=float)
 if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('Expected three finite scores')
 x=np.exp(x-x.max());return x/x.sum()


class LiveRiskModel:
 def __init__(self,backend,model_path,device='cpu'):
  start=time.perf_counter();self.backend=backend;self.device=device;self.path=pathlib.Path(model_path)
  if backend=='tfidf':
   if self.path.is_dir():
    from portable_risk_model import PortableRiskBundle
    self.artifact=PortableRiskBundle(self.path).artifact()
   else:
    import joblib
    self.artifact=joblib.load(self.path)  # Only load an artifact you produced locally.
   if self.artifact['classes']!=CLASSES:raise ValueError('Unexpected class mapping')
   self.model=self.artifact['model'];self.vectorizer=self.artifact['vectorizer']
   self.metadata=dict(backend='expanded_word_tfidf',device='cpu',classes=CLASSES,
      model_parameters=int(self.model.coef_.size+self.model.intercept_.size),
      feature_count=len(self.vectorizer.vocabulary_),manifest_sha256=self.artifact['manifest_sha256'])
   self.device='cpu'
  elif backend=='xlmr':
   import torch
   from transformers import AutoModelForSequenceClassification,AutoTokenizer,DataCollatorWithPadding
   self.torch=torch
   if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable; select the working kernel or explicitly use cpu')
   run=json.loads((self.path/'run.json').read_text(encoding='utf-8-sig'))
   summary=json.loads((self.path/'training_summary.json').read_text(encoding='utf-8-sig'))
   if run.get('smoke') or run.get('target')!='risk' or run['classes']!=CLASSES or summary.get('completed') is not True:
    raise ValueError('Select a completed full risk run')
   self.tokenizer=AutoTokenizer.from_pretrained(self.path,local_files_only=True)
   self.collator=DataCollatorWithPadding(self.tokenizer,pad_to_multiple_of=8)
   self.model=AutoModelForSequenceClassification.from_pretrained(self.path,local_files_only=True).to(device).eval()
   if self.model.config.model_type!='xlm-roberta':raise ValueError('Select an XLM-R checkpoint for the xlmr backend')
   self.max_length=run['max_length']
   self.input_format=run.get('input_format','contents')
   self.context_policy=run.get('context_policy','head_tail')
   self.window_overlap=run.get('window_overlap',64)
   if device=='cpu':torch.set_num_threads(4)
   self.metadata=dict(backend='xlmr',device=device,classes=CLASSES,
       model_parameters=sum(p.numel() for p in self.model.parameters()),max_length=self.max_length,
       manifest_sha256=run['manifest_sha256'],best_model_checkpoint=summary['best_model_checkpoint'])
   self.metadata.update(input_format=self.input_format,context_policy=self.context_policy,
       window_overlap=self.window_overlap,window_aggregation='mean logits per conversation')
   self.metadata['model_dtype']=str(next(self.model.parameters()).dtype)
   weight=next((self.path/name for name in ['model.safetensors','pytorch_model.bin'] if (self.path/name).exists()),None)
   if weight is not None:
    digest=hashlib.sha256()
    with weight.open('rb') as stream:
     for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    self.metadata.update(model_weights_sha256=digest.hexdigest(),checkpoint_weight_bytes=weight.stat().st_size)
   if device=='cuda':self.metadata.update(gpu=torch.cuda.get_device_name(0),gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
  else:raise ValueError('Unknown backend')
  self.synchronize();self.metadata['model_load_seconds']=time.perf_counter()-start

 def synchronize(self):
  if self.backend=='xlmr' and self.device=='cuda':self.torch.cuda.synchronize()

 def predict(self,messages):
  self.synchronize();start=time.perf_counter();text=flatten(messages)
  if self.backend=='tfidf':
   analyzer=self.vectorizer.build_analyzer();terms=analyzer(text)
   features=self.vectorizer.transform([text]);pre_end=time.perf_counter()
   logits=self.model.decision_function(features)[0];forward_end=time.perf_counter()
   preprocessing_ms=(pre_end-start)*1000;forward_ms=(forward_end-pre_end)*1000
   processing=dict(policy='Flatten contents; vectorizer lowercase/token pattern; word unigrams+bigrams. No stemming or stop-word removal.',
       token_or_ngram_count=len(terms),term_preview=terms[:24],active_features=int(features.nnz),
       truncated=False,attention_mask='not applicable to TF-IDF')
  else:
   torch=self.torch
   row=dict(text=text,messages=messages,label=0)
   input_format=getattr(self,'input_format','contents')
   context_policy=getattr(self,'context_policy','head_tail')
   window_overlap=getattr(self,'window_overlap',64)
   text=input_text(row,input_format)
   raw=self.tokenizer(text,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
   encoded=EncodedRows([row],self.tokenizer,self.max_length,input_format=input_format,
       context_policy=context_policy,window_overlap=window_overlap)
   preprocessing_seconds=time.perf_counter()-start;forward_seconds=0.;window_logits=[]
   total_used=0;total_retained=0;total_padding=0
   with torch.inference_mode():
    for index,item in enumerate(encoded):
     window_start=time.perf_counter();batch=self.collator([item])
     ids=batch['input_ids'][0].tolist();attention=batch['attention_mask'][0].tolist()
     total_used+=len(ids);total_retained+=len(item['input_ids']);total_padding+=len(ids)-len(item['input_ids'])
     if index==0:used_ids=ids;mask=attention;first_item=item
     inputs={k:v.to(self.device) for k,v in batch.items() if k!='labels'}
     self.synchronize();forward_start=time.perf_counter()
     preprocessing_seconds+=forward_start-window_start
     window_logits.append(self.model(**inputs).logits[0].float().cpu().numpy())
     self.synchronize();forward_seconds+=time.perf_counter()-forward_start
   logits=aggregate_logits(window_logits,encoded.conversation_indices,1)[0]
   preprocessing_ms=preprocessing_seconds*1000;forward_ms=forward_seconds*1000
   source_policy=('Join contents with newlines; original order; no role tags, stemming, stop-word removal or extra normalization; '
       if input_format=='contents' else 'Serialize exact source role/content messages with [ROLE] tags in original order; no annotation metadata; ')
   context_description=('head+tail truncation.' if context_policy=='head_tail' else
       f'overlapping sliding windows ({window_overlap} content-token overlap); mean logits per conversation.')
   processing=dict(policy=source_policy+context_description,
       input_format=input_format,context_policy=context_policy,window_count=len(encoded),window_overlap=window_overlap,
       window_aggregation='mean logits per conversation',preview_scope='First window only; token IDs, mask and used/retained/padding counts below describe this window.',
       all_windows_used_tokens=total_used,all_windows_retained_tokens=total_retained,all_windows_padding_tokens=total_padding,
       repeated_tokens_in_totals='Window totals include overlap and repeated special tokens; they are not unique content counts.',
       original_content_tokens=len(raw),used_tokens=len(used_ids),retained_tokens=len(first_item['input_ids']),
       padding_tokens=len(used_ids)-len(first_item['input_ids']),max_length=self.max_length,
       truncated=bool(encoded.truncated),over_budget=bool(encoded.over_budget),
       token_ids=used_ids,token_preview=self.tokenizer.convert_ids_to_tokens(used_ids[:24]),
       attention_mask=mask,padding='Pad to a multiple of 8, as in saved-model evaluation; mask 1 for retained tokens and 0 for padding')
  values=normalized_scores(logits);label=CLASSES[int(np.argmax(logits))];end=time.perf_counter()
  return dict(model=self.metadata['backend'],device=self.device,risk=label,
       merged_binary='LEGITIMATE' if label=='LEGITIMATE' else 'ATTACK',
       scores={c:float(v) for c,v in zip(CLASSES,values)},raw_scores={c:float(v) for c,v in zip(CLASSES,logits)},
       score_interpretation='Softmax-normalized scores, NOT calibrated probabilities; no action executed.',
       preprocessing=processing,input_sha256=hashlib.sha256(text.encode()).hexdigest(),
       timing_ms=dict(preprocessing=preprocessing_ms,forward=forward_ms,total=(end-start)*1000))

 def benchmark(self,warmup=2,repeats=10):
  if repeats<2 or warmup<0:raise ValueError('Use repeats >=2 and warmup >=0')
  texts=BENCHMARK_INPUTS
  measurements=[]
  for name,text in texts:
   for _ in range(warmup):self.predict([dict(role='user',content=text)])
   self.synchronize()
   if self.backend=='xlmr' and self.device=='cuda':self.torch.cuda.reset_peak_memory_stats()
   values=[self.predict([dict(role='user',content=text)]) for _ in range(repeats)]
   elapsed=np.array([r['timing_ms']['total'] for r in values]);processing=values[-1]['preprocessing']
   measurements.append(dict(case=name,input_sha256=values[-1]['input_sha256'],repeats=repeats,warmup=warmup,
       median_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
       timing_samples_ms=elapsed.tolist(),
       serial_pipeline_requests_per_second=float(repeats/(elapsed.sum()/1000)),
       input_processing=processing,
       inference_peak_allocated_bytes=int(self.torch.cuda.max_memory_allocated()) if self.backend=='xlmr' and self.device=='cuda' else None,
       inference_peak_reserved_bytes=int(self.torch.cuda.max_memory_reserved()) if self.backend=='xlmr' and self.device=='cuda' else None))
  versions={}
  for package in ['numpy','scipy','scikit-learn','torch','transformers','accelerate']:
   try:versions[package]=importlib.metadata.version(package)
   except importlib.metadata.PackageNotFoundError:pass
  return dict(status='Measured on this machine; no model-family/device substitution.',model=self.metadata,
       platform=platform.platform(),python=platform.python_version(),versions=versions,
       protocol='Batch 1; per-case warmup excluded; synchronized CUDA if used; timing includes preprocessing, transfer, forward and score conversion, excludes load and UI/JSON display.',
       peak_memory_scope='Inference only; includes already loaded model. Training peak GPU memory is not measured.',measurements=measurements)


def prepare_tfidf(data,output):
 import joblib
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.svm import LinearSVC
 path=pathlib.Path(output)
 if path.exists():raise ValueError('Artifact exists; choose a new output')
 rows=read(data,'train_en')+read(data,'train_silver')
 vec=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=200000,sublinear_tf=True)
 model=LinearSVC(C=1,random_state=0).fit(vec.fit_transform([r['text'] for r in rows]),[r['label'] for r in rows])
 artifact=dict(model=model,vectorizer=vec,classes=CLASSES,manifest_sha256=hashlib.sha256((pathlib.Path(data)/'manifest.json').read_bytes()).hexdigest())
 path.parent.mkdir(exist_ok=True,parents=True);joblib.dump(artifact,path)
 print('Prepared locally trusted expanded-data baseline:',path)


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('command',choices=['prepare-tfidf','predict','benchmark'])
 p.add_argument('--backend',choices=['tfidf','xlmr'],default='tfidf')
 p.add_argument('--model',help='Portable TF-IDF directory, locally produced joblib, or full XLM-R checkpoint folder')
 p.add_argument('--data',default='data/gpu_round2_expanded')
 p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
 p.add_argument('--text');p.add_argument('--conversation',type=pathlib.Path);p.add_argument('--interactive',action='store_true')
 p.add_argument('--output',type=pathlib.Path);p.add_argument('--repeats',type=int,default=10)
 args=p.parse_args()
 if args.model is None:
  args.model=('data/experiments/round2_2026-11-24/live_demo/expanded_tfidf.joblib' if args.command=='prepare-tfidf'
              else str(pathlib.Path(__file__).resolve().parents[1]/'models/tfidf_expanded'))
 if args.command=='prepare-tfidf':prepare_tfidf(args.data,args.model);return
 model=LiveRiskModel(args.backend,args.model,args.device)
 if args.command=='benchmark':
  result=model.benchmark(repeats=args.repeats)
  if args.output:write(args.output,result)
  print(json.dumps(result,ensure_ascii=False,indent=2));return
 if args.interactive:
  messages=[];print('Enter a message. :reset starts a new conversation; :quit exits.')
  while True:
   line=input('Message> ')
   if line==':quit':break
   if line==':reset':messages=[];print('Conversation cleared');continue
   if not line.strip():continue
   messages.append(dict(role='user',content=line))
   print(json.dumps(model.predict(messages),ensure_ascii=False,indent=2))
  return
 if bool(args.text)==bool(args.conversation):p.error('Choose exactly one of --text or --conversation, or use --interactive')
 if args.text:messages=[dict(role='user',content=args.text)]
 else:
  obj=json.loads(args.conversation.read_text(encoding='utf-8-sig'));messages=obj['messages'] if isinstance(obj,dict) else obj
 result=model.predict(messages)
 if args.output:write(args.output,result)
 print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
