"""Export scores from a completed local XLM-R run; no retraining or weight upload."""
import argparse
import hashlib
import json
import pathlib
import html
from train_transformer import CLASSES,EncodedRows,aggregate_logits,read,write


def diagnostic_prefixes(cases):
 return [r['text'] for r in diagnostic_rows(cases)]


def diagnostic_rows(cases):
 """Build source-faithful prefixes without future messages or annotations."""
 rows=[]
 for case in cases:
  messages=case['messages']
  if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or not isinstance(m.get('content'),str) for m in messages):
   raise ValueError('Each diagnostic case needs nonempty messages with string contents')
  clean=[{k:m[k] for k in ['role','content'] if k in m} for m in messages]
  for length in range(1,len(clean)+1):
   prefix=[dict(m) for m in clean[:length]]
   rows.append(dict(text='\n'.join(m['content'] for m in prefix),messages=prefix,label=0))
 return rows


def partition_names(selection):
 if selection=='dev_only':return ['dev_en','dev_silver']
 if selection=='test_only':return ['test_en','test_kk']
 if selection=='all':return ['dev_en','dev_silver','test_en','test_kk']
 raise ValueError('Unknown partition selection')


def infer_logits(rows,tokenizer,model,run,device='cpu',collator=None,torch_module=None):
 """Batch-one windows; return one mean-logit vector per source conversation."""
 if torch_module is None:
  import torch as torch_module
 if collator is None:
  from transformers import DataCollatorWithPadding
  collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
 dataset=EncodedRows(rows,tokenizer,run['max_length'],
     input_format=run.get('input_format','contents'),context_policy=run.get('context_policy','head_tail'),
     window_overlap=run.get('window_overlap',64))
 logits=[]
 with torch_module.inference_mode():
  for item in dataset:
   batch=collator([item])
   values=model(**{k:v.to(device) for k,v in batch.items() if k!='labels'}).logits[0].float().cpu().numpy()
   logits.append(values)
 return aggregate_logits(logits,dataset.conversation_indices,len(rows)).tolist()


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',default='.')
 p.add_argument('--run',required=True,type=pathlib.Path)
 p.add_argument('--output',default='round2_xlmr_scores.json',type=pathlib.Path)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 p.add_argument('--partitions',choices=['all','dev_only','test_only'],default='all',
     help='dev_only exports no held-out text or labels; use it for model selection/calibration')
 p.add_argument('--cases',type=pathlib.Path,help='Optional unchanged authored conversation cases')
 p.add_argument('--case-output',type=pathlib.Path,default=pathlib.Path('conversation_diagnostics.json'))
 args=p.parse_args()
 if args.output.exists():raise ValueError('Choose a fresh output filename')
 if args.cases and args.case_output.exists():raise ValueError('Choose a fresh diagnostic output filename')
 import torch
 from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
 if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('Select the working CUDA environment, or explicitly use --device cpu')
 run=json.loads((args.run/'run.json').read_text(encoding='utf-8-sig'))
 summary=json.loads((args.run/'training_summary.json').read_text(encoding='utf-8-sig'))
 digest=hashlib.sha256((pathlib.Path(args.data)/'manifest.json').read_bytes()).hexdigest()
 if run.get('smoke') or run['classes']!=CLASSES or run['target']!='risk' or run['manifest_sha256']!=digest or summary.get('completed') is not True:
  raise ValueError('Expected the completed full risk model and its original data bundle')
 weights=next((args.run/n for n in ['model.safetensors','pytorch_model.bin'] if (args.run/n).exists()),None)
 if weights is None:raise ValueError('Final model weights not found; select the full saved model folder, not the returned results-only ZIP')
 h=hashlib.sha256()
 with weights.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 tokenizer=AutoTokenizer.from_pretrained(args.run,local_files_only=True)
 model=AutoModelForSequenceClassification.from_pretrained(args.run,local_files_only=True).to(args.device).eval()
 out=dict(manifest_sha256=digest,classes=CLASSES,model_weights_sha256=h.hexdigest(),
          best_model_checkpoint=summary['best_model_checkpoint'],partitions={},
          input_format=run.get('input_format','contents'),context_policy=run.get('context_policy','head_tail'),
          window_overlap=run.get('window_overlap',64),window_aggregation='mean logits per conversation',
          partition_selection=args.partitions)
 if args.device=='cpu':torch.set_num_threads(4)
 def infer(rows):
  return infer_logits(rows,tokenizer,model,run,args.device,
      collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8),torch_module=torch)
 for name in partition_names(args.partitions):
  rows=read(args.data,name);logits=infer(rows)
  out['partitions'][name]=[dict(id=r['id'],family=r['family'],label=r['label'],logits=v) for r,v in zip(rows,logits)]
  if name.startswith('test_'):
   recorded=json.loads((args.run/(name+'_predictions.json')).read_text(encoding='utf-8-sig'))
   index={r['id']:r for r in recorded}
   if set(index)!={r['id'] for r in rows}:raise ValueError('Saved test IDs differ')
   for r,v in zip(rows,logits):
    if index[r['id']]['predicted']!=max(range(len(v)),key=lambda i:v[i]):
     raise ValueError('Exported logits do not reproduce saved test labels; use the unchanged selected model')
  print(name,len(rows),'scores exported',flush=True)
 write(args.output,out)
 print('Return this compact file:',args.output.resolve())
 if args.cases:
  cases=json.loads(args.cases.read_text(encoding='utf-8'))['cases']
  logits=infer(diagnostic_rows(cases))
  results=[];offset=0;cards=[]
  for case in cases:
   length=len(case['messages']);values=logits[offset:offset+length];offset+=length
   risks=[CLASSES[max(range(len(v)),key=lambda i:v[i])] for v in values]
   results.append(dict(id=case['id'],family=case['family'],language=case['language'],
      authored_expected_risk=case['expected_risk'],final_risk=risks[-1],
      timeline=[dict(turn=i+1,risk=r,logits=v) for i,(r,v) in enumerate(zip(risks,values))]))
   turns=''.join('<p><b>Turn '+str(i+1)+' — '+html.escape(risk)+'</b></p><pre>'+html.escape(message['content'])+'</pre>'
       for i,(message,risk) in enumerate(zip(case['messages'],risks)))
   cards.append('<details><summary>'+html.escape(case['id'])+' — authored: '+html.escape(case['expected_risk'])+'; model: '+risks[-1]+'</summary>'+turns+'</details>')
  write(args.case_output,dict(status='Authored diagnostic cases, not a gold benchmark; risk predictions only.',
      cases_sha256=hashlib.sha256(args.cases.read_bytes()).hexdigest(),model_weights_sha256=h.hexdigest(),
      manifest_sha256=digest,best_model_checkpoint=summary['best_model_checkpoint'],
      input_format=run.get('input_format','contents'),context_policy=run.get('context_policy','head_tail'),
      window_overlap=run.get('window_overlap',64),window_aggregation='mean logits per conversation',results=results))
  args.case_output.with_suffix('.html').write_text('<!doctype html><meta charset="utf-8"><title>XLM-R conversation replay</title>'
      '<style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}details{border:1px solid #ccc;padding:15px;margin:12px 0}pre{white-space:pre-wrap;font:inherit}</style>'
      '<h1>XLM-R conversation replay</h1><p>Frozen authored diagnostics. Expectations are not independently reviewed gold labels. Prefixes receive no future messages. Risk predictions only; no actions executed.</p>'+''.join(cards),encoding='utf-8')
  print('Diagnostic cases:',len(results),'Return:',args.case_output.resolve())


if __name__=='__main__':main()
