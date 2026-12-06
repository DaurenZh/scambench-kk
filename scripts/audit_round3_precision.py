"""Inference-only development audit of FP32 versus Trainer-style CUDA BF16.

Drop this ADDITIVE script into the unchanged original round-three Windows bundle.
No training, installation, test-partition access, or original-file overwrite.
"""
import argparse
import csv
import hashlib
import importlib
import importlib.metadata
import json
import math
import pathlib
import re
import sys
import time
import zipfile

CLASSES=['LEGITIMATE','SUSPICIOUS','SCAM']
FROZEN_PLAN_SHA='1c75a09c4afb11b3aa0c1158ca59c72de6fccd85529ded465b1fd98e9ff9bc67'
FROZEN_CHECKSUMS_SHA='53eed22b77016deabb7f3102cda851c259ce75eac28ebdc0b0aaa76ec8b629e9'
FROZEN_SOURCES={
 'train_transformer.py':'c9ed88dd36a01c233c298c7cbd2c2df7bee7b58ab174aca43ed96f27b57cdf5d',
 'export_xlmr_scores.py':'5ebd0a226f8bd9d141a3bf0c4f5a393b361cc4d2e38ed2fa9f05726826816428',
 'run_round3.py':'ac84bc74257a87e330734eb086220b26e95e998587cbc59cb36b53eded76aa8f',
 'gpu_launcher.py':'bf71a4ce04c5b5d1719dc373d1646640bf8b89cf070a6bd0b567a0e38656fb84'}
RUNS={'data_base_s42':'base','data_en_plus_s42':'en_plus','data_kk_plus_s42':'kk_plus','data_both_s42':'both'}
DEV_NAMES=('dev_en','dev_silver')
DEV_COUNTS={'dev_en':1208,'dev_silver':399}
METRIC_NAMES=('macro_f1','binary_macro_f1','accuracy','attack_misses','legitimate_false_alarms','scam_recall')


def load(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):pathlib.Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
 return h.hexdigest()
def suffix(path):return re.split(r'[\\/]',str(path))[-1]


def verify_sources(bundle):
 """Verify pinned source files and DEV bytes only; never open a train/test JSONL."""
 bundle=pathlib.Path(bundle).resolve()
 if sha(bundle/'plan.json')!=FROZEN_PLAN_SHA:raise ValueError('Frozen round-three plan fingerprint differs')
 if sha(bundle/'checksums.json')!=FROZEN_CHECKSUMS_SHA:raise ValueError('Frozen source checksum ledger differs')
 checks=load(bundle/'checksums.json');plan=load(bundle/'plan.json');fingerprints={'plan.json':FROZEN_PLAN_SHA,'checksums.json':FROZEN_CHECKSUMS_SHA}
 for name,digest in FROZEN_SOURCES.items():
  if checks.get(name)!=digest or sha(bundle/name)!=digest:raise ValueError('Frozen source differs: '+name)
  fingerprints[name]=digest
 datasets={}
 for dataset in RUNS.values():
  name='datasets/'+dataset+'/manifest.json';path=bundle/name
  if sha(path)!=checks.get(name):raise ValueError('Dataset manifest differs: '+dataset)
  manifest=load(path)
  if manifest.get('classes')!=CLASSES:raise ValueError('Unexpected class mapping')
  fingerprints[name]=sha(path);datasets[dataset]={}
  for part in DEV_NAMES:
   name='datasets/'+dataset+'/'+part+'.jsonl';path=bundle/name
   if sha(path)!=checks.get(name) or sha(path)!=manifest['sha256'].get(part+'.jsonl'):raise ValueError('Development data differs: '+name)
   rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
   if len(rows)!=DEV_COUNTS[part] or len({r['id'] for r in rows})!=len(rows):raise ValueError('Development count/IDs differ')
   if any(type(r.get('label')) is not int or r['label'] not in [0,1,2] for r in rows):raise ValueError('Invalid development labels')
   datasets[dataset][part]=rows;fingerprints[name]=sha(path)
  if dataset!='base' and datasets[dataset]!=datasets['base']:raise ValueError('Four runs do not share identical development rows')
 return plan,datasets,fingerprints


def verify_run_metadata(folder,planned,manifest_sha):
 folder=pathlib.Path(folder);run=load(folder/'run.json');summary=load(folder/'training_summary.json')
 resource=load(folder/'training_resources.json');logged=load(folder/'validation_metrics.json');history=load(folder/'training_log.json')
 if run.get('smoke') or run.get('target')!='risk' or run.get('classes')!=CLASSES:raise ValueError('Expected a full risk run')
 for key,value in planned.items():
  if key in ['id','group','dataset']:continue
  if run.get(key)!=value:raise ValueError('Run differs from frozen plan: '+key)
 if run.get('manifest_sha256')!=manifest_sha or run.get('runner_script_sha256')!=FROZEN_SOURCES['train_transformer.py']:raise ValueError('Run data/source identity differs')
 if suffix(run.get('data',''))!=planned['dataset'] or suffix(run.get('output',''))!=planned['id']:raise ValueError('Run folder/data identity differs')
 if not summary.get('completed') or summary.get('global_step')!=1000 or summary.get('actual_optimizer_updates')!=1000 or summary.get('configured_max_updates')!=1000:raise ValueError('Four completed 1,000-update runs are required')
 if suffix(summary.get('best_model_checkpoint',''))!='checkpoint-1000':raise ValueError('Unexpected selected checkpoint; inspect before comparing precision')
 if run.get('epochs')!=8 or summary.get('configured_epochs')!=8:raise ValueError('Original eight-epoch upper-bound metadata differs')
 if run.get('training_protocol')!={'max_steps':1000,'eval_strategy':'steps','eval_steps':250,'save_steps':250,'warmup_steps':100,'warmup_ratio':0.0,'learning_rate':2e-5,'lr_scheduler_type':'linear'}:raise ValueError('Recorded fixed-update schedule differs')
 if resource.get('training_precision')!='bf16':raise ValueError('This audit targets the reported Trainer BF16 runs')
 if not math.isclose(float(summary['best_metric']),float(logged['eval_macro_f1']),abs_tol=1e-12):raise ValueError('Restored validation metric differs from selected checkpoint')
 matches=[entry for entry in history if entry.get('step')==1000 and 'eval_macro_f1' in entry]
 if not matches or not any(math.isclose(entry['eval_macro_f1'],summary['best_metric'],abs_tol=1e-12) for entry in matches):raise ValueError('Selected metric not present in training history')
 return run,summary,logged,resource


def align_scores(scores,rows,run,summary,weights_sha):
 if scores.get('classes')!=CLASSES or scores.get('partition_selection')!='dev_only' or set(scores.get('partitions',{}))!=set(DEV_NAMES):raise ValueError('Expected development-only score export')
 if scores.get('manifest_sha256')!=run['manifest_sha256'] or scores.get('model_weights_sha256')!=weights_sha or scores.get('best_model_checkpoint')!=summary['best_model_checkpoint']:raise ValueError('Score model/data/checkpoint identity differs')
 for key,default in [('input_format','contents'),('context_policy','head_tail'),('window_overlap',64)]:
  if scores.get(key,default)!=run.get(key,default):raise ValueError('Score preprocessing differs')
 aligned={}
 for name in DEV_NAMES:
  values=scores['partitions'][name];index={r['id']:r for r in values}
  if len(index)!=len(values) or set(index)!={r['id'] for r in rows[name]}:raise ValueError('Score IDs differ from development data')
  aligned[name]=[]
  for row in rows[name]:
   value=index[row['id']]
   if (value['family'],value['label'])!=(row['family'],row['label']):raise ValueError('Score family/label differs')
   logits=value['logits']
   if len(logits)!=3 or any(not math.isfinite(float(x)) for x in logits):raise ValueError('Invalid exported logits')
   aligned[name].append([float(x) for x in logits])
 return aligned


def compare_metrics(computed,logged,counts):
 """Match metric values and aggregate error COUNTS, not unavailable logged IDs."""
 details={};all_metrics=True;all_counts=True
 for scope,prefix,n in [('pooled','',sum(counts.values())),('en','en_',counts['dev_en']),('kk','kk_',counts['dev_silver'])]:
  values={};matches=[]
  for metric in METRIC_NAMES:
   key=prefix+metric;expected=float(logged['eval_'+key]);actual=float(computed[key])
   match=math.isclose(actual,expected,rel_tol=0,abs_tol=1e-10)
   values[metric]={'computed':actual,'logged':expected,'difference':actual-expected,'matches':match};matches.append(match)
  observed_errors=round((1-computed[prefix+'accuracy'])*n);logged_errors=round((1-float(logged['eval_'+prefix+'accuracy']))*n)
  binary_observed=int(computed[prefix+'attack_misses']+computed[prefix+'legitimate_false_alarms'])
  binary_logged=int(logged['eval_'+prefix+'attack_misses']+logged['eval_'+prefix+'legitimate_false_alarms'])
  count_match=observed_errors==logged_errors and binary_observed==binary_logged
  all_counts=all_counts and count_match;all_metrics=all_metrics and all(matches)
  details[scope]={'n':n,'metrics':values,'three_class_errors':{'computed':observed_errors,'logged':logged_errors,'matches':observed_errors==logged_errors},
    'binary_errors':{'computed':binary_observed,'logged':binary_logged,'matches':binary_observed==binary_logged}}
 return {'all_metrics_match_logged':all_metrics,'all_aggregate_error_counts_match_logged':all_counts,'scopes':details,
         'scope':'Aggregate metric/count comparison only. Logged Trainer per-item predictions are unavailable; equal counts do not prove identical labels.'}


def compare_predictions(first,second,rows):
 result={}
 for part in DEV_NAMES:
  a=[max(range(3),key=lambda i:v[i]) for v in first[part]];b=[max(range(3),key=lambda i:v[i]) for v in second[part]]
  result[part]={'n':len(a),'changed_three_class_predictions':sum(x!=y for x,y in zip(a,b)),
    'changed_binary_predictions':sum((x==0)!=(y==0) for x,y in zip(a,b)),
    'bf16_fixes_vs_fp32':sum(x!=r['label'] and y==r['label'] for x,y,r in zip(a,b,rows[part])),
    'bf16_regressions_vs_fp32':sum(x==r['label'] and y!=r['label'] for x,y,r in zip(a,b,rows[part])),
    'max_absolute_logit_difference':max(abs(x-y) for u,v in zip(first[part],second[part]) for x,y in zip(u,v))}
 return result


def cuda_environment(torch):
 result={'torch':torch.__version__,'cuda_runtime':torch.version.cuda,'cuda_available':bool(torch.cuda.is_available())}
 if not result['cuda_available']:raise ValueError('Select the existing Windows CUDA kernel; this comparison requires CUDA')
 result.update(gpu=torch.cuda.get_device_name(0),compute_capability=list(torch.cuda.get_device_capability(0)),
               default_bf16_query=bool(torch.cuda.is_bf16_supported()))
 try:result['native_bf16']=bool(torch.cuda.is_bf16_supported(including_emulation=False));result['native_bf16_query']='including_emulation=False'
 except TypeError:result['native_bf16']=None;result['native_bf16_query']='API does not expose including_emulation; native support is unknown'
 result['native_scope']='Capability query only; requested BF16 autocast is not a native-hardware-speed claim.'
 result['matmul_allow_tf32']=bool(torch.backends.cuda.matmul.allow_tf32)
 result['cudnn_allow_tf32']=bool(torch.backends.cudnn.allow_tf32)
 result['packages']={name:importlib.metadata.version(name) for name in ['transformers','accelerate','scikit-learn','numpy']}
 return result


def bf16_context(torch):return torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=True)


def score_payload(run,summary,weights_sha,parts,provenance):
 return {'manifest_sha256':run['manifest_sha256'],'classes':CLASSES,'model_weights_sha256':weights_sha,
   'best_model_checkpoint':summary['best_model_checkpoint'],'partition_selection':'dev_only',
   'input_format':run.get('input_format','contents'),'context_policy':run.get('context_policy','head_tail'),
   'window_overlap':run.get('window_overlap',64),'window_aggregation':'mean logits per conversation',
   'precision_provenance':provenance,'partitions':parts}


def audit(bundle,runs_root,out):
 bundle=pathlib.Path(bundle).resolve();runs_root=pathlib.Path(runs_root).resolve();out=pathlib.Path(out).resolve()
 archive=out.with_suffix('.zip')
 if out.exists() or archive.exists():raise ValueError('Choose a fresh --out directory; audit evidence is immutable')
 plan,datasets,fingerprints=verify_sources(bundle);planned={r['id']:r for r in plan['runs']};prepared={}
 for runid,dataset in RUNS.items():
  folder=runs_root/runid
  run,summary,logged,resource=verify_run_metadata(folder,planned[runid],fingerprints['datasets/'+dataset+'/manifest.json'])
  weights=next((folder/name for name in ['model.safetensors','pytorch_model.bin'] if (folder/name).is_file()),None)
  if weights is None:raise ValueError('Complete saved model weights required on Windows: '+runid+'; returned results-only folders cannot run inference')
  digest=sha(weights);config=load(folder/'config.json')
  if config.get('model_type')!='xlm-roberta' or config.get('hidden_size')!=768 or config.get('num_hidden_layers')!=12 or config.get('num_attention_heads')!=12:raise ValueError('Unexpected model architecture')
  if [config.get('id2label',{}).get(str(i)) for i in range(3)]!=CLASSES:raise ValueError('Saved model label mapping differs')
  checkpoint=folder/suffix(summary['best_model_checkpoint'])/'trainer_state.json'
  checkpoint_status={'trainer_state_present':checkpoint.is_file(),'selected_checkpoint':suffix(summary['best_model_checkpoint'])}
  if checkpoint.is_file():
   state=load(checkpoint)
   if state.get('global_step')!=1000 or not math.isclose(float(state.get('best_metric',float('nan'))),float(summary['best_metric']),abs_tol=1e-12):raise ValueError('Saved checkpoint state differs from summary')
   checkpoint_status['trainer_state_sha256']=sha(checkpoint)
  fp32path=folder/'dev_scores.json';fp32=load(fp32path) if fp32path.is_file() else None
  if fp32 is not None:align_scores(fp32,datasets[dataset],run,summary,digest)
  prepared[runid]={'folder':folder,'run':run,'summary':summary,'logged':logged,'resource':resource,'weights_sha256':digest,
    'fp32':fp32,'fp32_source_sha256':sha(fp32path) if fp32 is not None else None,'checkpoint':checkpoint_status,
    'source_sha256':{name:sha(folder/name) for name in ['run.json','training_summary.json','training_resources.json','validation_metrics.json','training_log.json','config.json']}}
 # Resolve frozen local helper modules only after their byte hashes have passed.
 sys.path.insert(0,str(bundle))
 for module_name in ['train_transformer','export_xlmr_scores']:
  existing=sys.modules.get(module_name)
  if existing is not None and pathlib.Path(existing.__file__).resolve()!=bundle/(module_name+'.py'):raise ValueError('An unfrozen helper is already imported; run this audit in the provided child process')
 helpers=importlib.import_module('train_transformer');exporter=importlib.import_module('export_xlmr_scores')
 import torch
 from transformers import AutoModelForSequenceClassification,AutoTokenizer,DataCollatorWithPadding
 environment=cuda_environment(torch)
 out.mkdir(parents=True);started=time.perf_counter()
 report={'schema':'round3-precision-audit-v1','status':'RUNNING','plan_sha256':FROZEN_PLAN_SHA,
   'scope':'Development-only inference audit of four already completed fixed-1,000-update runs; no test partitions read and no training.',
   'source_sha256':fingerprints,'audit_script_sha256':sha(pathlib.Path(__file__)),'environment':environment,'runs':{},
   'limits':['BF16 autocast aims to match reported Trainer evaluation; exact reproduction is checked, not assumed.',
             'Weights remain FP32; BF16 autocast does not imply native BF16 hardware acceleration.',
             'Equal aggregate errors do not establish identical per-item predictions against unavailable Trainer predictions.',
             'Reported differences remain single-seed exploratory development comparisons; no test-based choices.']}
 write(out/'comparison.json',report)
 try:
  for runid,dataset in RUNS.items():
   source=prepared[runid];folder=source['folder'];run=source['run'];summary=source['summary'];dest=out/runid;dest.mkdir()
   tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
   model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float32).float().to('cuda').eval()
   if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Audit weights must stay FP32')
   collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
   rows=datasets[dataset]
   fp32=source['fp32']
   if fp32 is None:
    parts={}
    with torch.autocast(device_type='cuda',enabled=False):
     for name in DEV_NAMES:
      logits=exporter.infer_logits(rows[name],tokenizer,model,run,'cuda',collator=collator,torch_module=torch)
      parts[name]=[{'id':r['id'],'family':r['family'],'label':r['label'],'logits':v} for r,v in zip(rows[name],logits)]
    fp32=score_payload(run,summary,source['weights_sha256'],parts,{'weights_dtype':'float32','forward':'FP32; CUDA autocast disabled','origin':'new inference in this audit'})
   else:
    fp32=dict(fp32,precision_provenance={'weights_dtype':'float32','forward':'Existing exporter without autocast; inferred FP32 from frozen source, not a prior recorded dtype field.',
      'origin':'reused unchanged valid existing dev_scores.json','source_sha256':source['fp32_source_sha256']})
   first=align_scores(fp32,rows,run,summary,source['weights_sha256']);write(dest/'dev_scores_fp32.json',fp32)
   parts={};torch.cuda.synchronize()
   with bf16_context(torch):
    for name in DEV_NAMES:
     logits=exporter.infer_logits(rows[name],tokenizer,model,run,'cuda',collator=collator,torch_module=torch)
     parts[name]=[{'id':r['id'],'family':r['family'],'label':r['label'],'logits':v} for r,v in zip(rows[name],logits)]
     print(runid,name,len(rows[name]),'BF16 development scores exported',flush=True)
   torch.cuda.synchronize()
   bf16=score_payload(run,summary,source['weights_sha256'],parts,{'weights_dtype':'float32','forward':'torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)',
      'evaluation_mode':True,'gradient_mode':'inference_mode in frozen infer_logits','batch_size':1,'padding_multiple':8,
      'logit_export_dtype':'float32 after forward','native_bf16':environment['native_bf16'],
      'purpose':'Match Trainer-style reported BF16 precision; exact reproduction is not guaranteed.'})
   second=align_scores(bf16,rows,run,summary,source['weights_sha256']);write(dest/'dev_scores_bf16.json',bf16)
   pooled=rows['dev_en']+rows['dev_silver']
   fpmetrics=helpers.development_metrics(first['dev_en']+first['dev_silver'],pooled,CLASSES)
   bfmetrics=helpers.development_metrics(second['dev_en']+second['dev_silver'],pooled,CLASSES)
   result={'dataset':dataset,'source_sha256':source['source_sha256'],'model_weights_sha256':source['weights_sha256'],
     'checkpoint':source['checkpoint'],'recorded_training_precision':source['resource']['training_precision'],
     'recorded_packages':run['packages'],'current_packages_match_recorded':all(environment['torch']==v if k=='torch' else environment['packages'].get(k)==v for k,v in run['packages'].items()),
     'fp32_existing_source_sha256':source['fp32_source_sha256'],
     'logged_development_metrics':{key.removeprefix('eval_'):value for key,value in source['logged'].items() if key.removeprefix('eval_') in fpmetrics},
     'fp32_metrics':fpmetrics,'bf16_metrics':bfmetrics,
     'fp32_vs_logged':compare_metrics(fpmetrics,source['logged'],DEV_COUNTS),'bf16_vs_logged':compare_metrics(bfmetrics,source['logged'],DEV_COUNTS),
     'bf16_vs_fp32_predictions':compare_predictions(first,second,rows),
     'output_sha256':{name:sha(dest/name) for name in ['dev_scores_fp32.json','dev_scores_bf16.json']}}
   write(dest/'comparison.json',result);report['runs'][runid]=result;write(out/'comparison.json',report)
   del model,tokenizer,collator;torch.cuda.empty_cache()
  all_match=all(r['bf16_vs_logged']['all_metrics_match_logged'] and r['bf16_vs_logged']['all_aggregate_error_counts_match_logged'] for r in report['runs'].values())
  report.update(status='COMPLETED_BF16_AGGREGATES_MATCH_LOGS' if all_match else 'COMPLETED_WITH_REPRODUCTION_MISMATCH',elapsed_seconds=time.perf_counter()-started)
  report['rankings']={}
  for scope,prefix in [('pooled',''),('en','en_'),('kk','kk_')]:
   report['rankings'][scope]={precision:sorted([{'run':runid,'macro_f1':values[metric][prefix+'macro_f1']} for runid,values in report['runs'].items()],key=lambda r:r['macro_f1'],reverse=True)
     for precision,metric in [('logged_trainer','logged_development_metrics'),('fp32','fp32_metrics'),('bf16','bf16_metrics')]}
  write(out/'comparison.json',report)
 except Exception as exc:
  report.update(status='FAILED',exception_type=type(exc).__name__,message=str(exc));write(out/'comparison.json',report);raise
 finally:
  # Compact transfer always retains partial/failure provenance; no model/prompt files.
  with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
   for path in sorted(out.rglob('*.json')):z.write(path,path.relative_to(out))
 print('Audit status:',report['status'],'Return:',archive,flush=True)
 return report


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--bundle',type=pathlib.Path,default=pathlib.Path.cwd())
 parser.add_argument('--runs-root',type=pathlib.Path,help='Complete saved model parent, normally original bundle/round3_results')
 parser.add_argument('--out',type=pathlib.Path,default=pathlib.Path('round3_precision_audit'))
 args=parser.parse_args(argv);bundle=args.bundle.resolve()
 audit(bundle,args.runs_root or bundle/'round3_results',args.out)


if __name__=='__main__':main()
