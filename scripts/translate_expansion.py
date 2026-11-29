"""Resumable local NLLB translation with chunking and entity-integrity checks.

Automatic checks do not establish semantic equivalence or label correctness.
Failed messages quarantine a conversation; never silently retain long English text.
"""
import argparse
import collections
import json
import pathlib
import re
import time
from translate_train import PATTERNS,PLACEHOLDER,mask_entities,restore_entities
from train_transformer import write


def chunks(text,limit=400):
    result=[];remaining=text
    while len(remaining)>limit:
        cut=remaining.rfind(' ',0,limit)
        if cut<limit//2:cut=limit
        # Do not split a protected placeholder.
        for match in PLACEHOLDER.finditer(remaining):
            if match.start()<cut<match.end():cut=match.start() or match.end();break
        result.append(remaining[:cut]);remaining=remaining[cut:]
    if remaining:result.append(remaining)
    return result


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--queue',type=pathlib.Path,default=pathlib.Path('data/experiments/round2_2026-11-24/expansion_review/translation_queue.jsonl'))
 p.add_argument('--output',type=pathlib.Path,default=pathlib.Path('data/experiments/round2_2026-11-24/expansion_translation'))
 p.add_argument('--max-messages',type=int,default=0,help='A positive limit makes a smoke/partial run; zero processes the full queue')
 p.add_argument('--reuse-silver-memory',action='store_true',help='Reuse exact source-message translations from the earlier silver dataset after entity checks')
 args=p.parse_args();args.output.mkdir(exist_ok=True,parents=True)
 rows=[json.loads(s) for s in args.queue.read_text().splitlines()]
 distinct=sorted({m.get('content') or '' for r in rows for m in r['messages']})
 cachepath=args.output/'message_cache.jsonl';cache={}
 if cachepath.exists():
  for line in cachepath.read_text().splitlines():
   r=json.loads(line);cache[r['source']]=r
 if args.reuse_silver_memory:
  import pandas as pd
  merged=pd.concat([pd.read_parquet(pathlib.Path('data/merged')/(n+'.parquet')) for n in ['train','validation','test']]).set_index('id')
  old=pd.read_parquet('data/silver/silver_kk.parquet');memory={};needed=set(distinct)-set(cache)
  for r in old.to_dict('records'):
   source=json.loads(merged.loc[r['translated_from'],'messages']);target=json.loads(r['messages'])
   if len(source)!=len(target):continue
   for a,b in zip(source,target):
    a=a.get('content') or '';b=b.get('content') or ''
    if a not in needed or a==b or not re.search('[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі]',b):continue
    _,entities=mask_entities(a)
    if any(b.count(e)<entities.count(e) for e in set(entities)):continue
    memory.setdefault(a,set()).add(b)
  with cachepath.open('a',encoding='utf-8') as f:
   for a,targets in memory.items():
    if len(targets)!=1:continue
    item=dict(source=a,translation=next(iter(targets)),status='pass',reason=None,provenance='exact_message_memory_from_existing_silver')
    cache[a]=item;f.write(json.dumps(item,ensure_ascii=False)+'\n')
  print('Reused existing translations:',sum(r.get('provenance') is not None for r in cache.values()),flush=True)
 pending=[s for s in distinct if s not in cache]
 if args.max_messages:pending=pending[:args.max_messages]
 if pending:
  import torch
  from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
  from huggingface_hub import snapshot_download
  torch.set_num_threads(4)
  name='facebook/nllb-200-distilled-600M'
  local=snapshot_download(name,local_files_only=True)
  tokenizer=AutoTokenizer.from_pretrained(local,src_lang='eng_Latn',local_files_only=True)
  model=AutoModelForSeq2SeqLM.from_pretrained(local,local_files_only=True,use_safetensors=False).eval()
  target=tokenizer.convert_tokens_to_ids('kaz_Cyrl');start=time.monotonic()
  with cachepath.open('a',encoding='utf-8') as f:
   for i,source in enumerate(pending):
    if not source.strip():
     item=dict(source=source,translation=source,status='pass',reason=None)
     cache[source]=item;f.write(json.dumps(item,ensure_ascii=False)+'\n');f.flush();continue
    masked,entities=mask_entities(source)
    translated=[];reason=None
    for piece in chunks(masked):
     encoded=tokenizer(piece,return_tensors='pt',truncation=False)
     if encoded['input_ids'].shape[1]>512:reason='input_chunk_too_many_tokens';break
     with torch.inference_mode():
      result=model.generate(**encoded,forced_bos_token_id=target,max_new_tokens=512,num_beams=1)
     if result.shape[1]>=512:reason='output_reached_token_limit';break
     translated.append(tokenizer.decode(result[0],skip_special_tokens=True))
    raw=' '.join(translated)
    expected=collections.Counter(range(len(entities)))
    observed=collections.Counter(int(m.group(1)) for m in PLACEHOLDER.finditer(raw))
    if observed!=expected:reason=reason or 'protected_placeholder_mismatch'
    restored=restore_entities(raw,entities)
    if source.strip() and len(re.findall('[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі]',restored))<3:reason=reason or 'no_cyrillic_prose'
    # Require every protected literal to survive restoration.
    if any(restored.count(e)<entities.count(e) for e in set(entities)):reason=reason or 'entity_missing_after_restore'
    item=dict(source=source,translation=restored,status='pass' if reason is None else 'quarantined',reason=reason)
    cache[source]=item;f.write(json.dumps(item,ensure_ascii=False)+'\n');f.flush()
    if (i+1)%10==0 or i+1==len(pending):
     print('Translated',i+1,'/',len(pending),'messages; seconds',round(time.monotonic()-start),flush=True)
     write(args.output/'progress.json',dict(cached_messages=len(cache),total_messages=len(distinct),
       newly_processed=i+1,pending_at_start=len(pending),elapsed_seconds=time.monotonic()-start))
 complete=all(s in cache for s in distinct);accepted=[];quarantine=[]
 for r in rows:
  sources=[m.get('content') or '' for m in r['messages']]
  if not all(s in cache for s in sources):continue
  if any(cache[s]['status']!='pass' for s in sources):quarantine.append(r['id']);continue
  updated=[dict(m,content=cache[s]['translation']) for m,s in zip(r['messages'],sources)]
  accepted.append(dict(id=r['id']+'::kk_mt_round2',family=r['family'],label=r['label'],decision=r['decision'],language='kk',
                       text='\n'.join(m['content'] for m in updated),translated_from=r['id']))
 (args.output/'silver_kk.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in accepted))
 write(args.output/'translation_audit.json',dict(complete=complete,total_messages=len(distinct),cached_messages=len(cache),
   source_rows=len(rows),accepted_conversations=len(accepted),quarantined_source_ids=quarantine,
   status='Machine translation with automatic checks; native-speaker semantic review pending.',
   policy='Chunk long messages; no silent English fallback. Quarantine failed placeholders or missing entity literals.'))
 print('Queue complete:',complete,'accepted conversations:',len(accepted),'quarantined:',len(quarantine),flush=True)


if __name__=='__main__':main()
