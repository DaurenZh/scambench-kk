"""Export scores from a completed local XLM-R run; no retraining or weight upload."""
import argparse
import hashlib
import json
import pathlib
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from train_transformer import CLASSES,EncodedRows,read,write


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--data',default='.')
 p.add_argument('--run',required=True,type=pathlib.Path)
 p.add_argument('--output',default='round2_xlmr_scores.json',type=pathlib.Path)
 p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
 args=p.parse_args()
 if args.output.exists():raise ValueError('Choose a fresh output filename')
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
          best_model_checkpoint=summary['best_model_checkpoint'],partitions={})
 if args.device=='cpu':torch.set_num_threads(4)
 for name in ['dev_en','dev_silver','test_en','test_kk']:
  rows=read(args.data,name);dataset=EncodedRows(rows,tokenizer,run['max_length'])
  loader=DataLoader(dataset,batch_size=1,collate_fn=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8))
  logits=[]
  with torch.inference_mode():
   for batch in loader:
    values=model(**{k:v.to(args.device) for k,v in batch.items() if k!='labels'}).logits.float().cpu()
    if not torch.isfinite(values).all():raise ValueError('Nonfinite model scores')
    logits.extend(values.tolist())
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


if __name__=='__main__':main()
