"""Additive seed-replication stage for BASE and BASE+English additions.

The original plan, datasets and c9ed88 training runner stay unchanged. This stage
was selected after the four-way development screen and matching-precision audit.
Only seed 0/1 runs listed in the sidecar are launched. No test files are read.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import os
import pathlib
import shutil
import statistics
import sys
import tempfile
import zipfile

PLAN_NAME='ROUND3_REPLICATION_PLAN.json'
TOOLS_CHECKS='round3_replication_tools_checksums.json'
CLASSES=['LEGITIMATE','SUSPICIOUS','SCAM']
DEV_NAMES=['dev_en','dev_silver']
PARTS=['train_en','train_silver',*DEV_NAMES]
FROZEN_PLAN_SHA='1c75a09c4afb11b3aa0c1158ca59c72de6fccd85529ded465b1fd98e9ff9bc67'
FROZEN_CHECKSUMS_SHA='53eed22b77016deabb7f3102cda851c259ce75eac28ebdc0b0aaa76ec8b629e9'
FROZEN_SOURCES={
 'train_transformer.py':'c9ed88dd36a01c233c298c7cbd2c2df7bee7b58ab174aca43ed96f27b57cdf5d',
 'export_xlmr_scores.py':'5ebd0a226f8bd9d141a3bf0c4f5a393b361cc4d2e38ed2fa9f05726826816428',
 'run_round3.py':'ac84bc74257a87e330734eb086220b26e95e998587cbc59cb36b53eded76aa8f',
 'gpu_launcher.py':'bf71a4ce04c5b5d1719dc373d1646640bf8b89cf070a6bd0b567a0e38656fb84'}
REVISION='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'
RUN_IDS=['replicate_base_s0','replicate_en_plus_s0','replicate_base_s1','replicate_en_plus_s1']
ARTIFACTS=['run.json','training_summary.json','training_resources.json','validation_metrics.json','training_log.json','console.log']
METRICS=['macro_f1','binary_macro_f1','accuracy','attack_misses','legitimate_false_alarms','scam_recall']
METRIC_KEYS=[prefix+metric for prefix in ['', 'en_', 'kk_'] for metric in METRICS]
EXPORT_DIR='seed_dev_exports'


def load(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):pathlib.Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def suffix(value):return str(value).replace('\\','/').rstrip('/').split('/')[-1]
def frozen_schedule():return dict(max_steps=1000,eval_strategy='steps',eval_steps=250,save_steps=250,warmup_steps=100,warmup_ratio=0.,learning_rate=2e-5,lr_scheduler_type='linear')
def equal_number(first,second):
 return isinstance(first,(int,float)) and isinstance(second,(int,float)) and math.isfinite(first) and math.isfinite(second) and abs(first-second)<=1e-10


def stage_plan(root):
 root=pathlib.Path(root).resolve();path=root/PLAN_NAME;plan=load(path)
 if plan.get('schema')!='round3-seed-replication-v1' or plan.get('parent_plan_sha256')!=FROZEN_PLAN_SHA:
  raise ValueError('Unexpected replication sidecar or parent plan')
 tools=load(root/TOOLS_CHECKS)
 for name in ['replicate_round3.py',PLAN_NAME]:
  if tools.get(name)!=sha(root/name):raise ValueError('Replication tool/sidecar fingerprint differs: '+name)
 if [r.get('id') for r in plan.get('runs',[])]!=RUN_IDS:raise ValueError('Sidecar must contain exactly the four selected seed runs')
 if (set(plan.get('seed42',{}))!={'base','en_plus'}
     or any(plan['seed42'][dataset].get('id')!='data_'+dataset+'_s42' for dataset in ['base','en_plus'])):
  raise ValueError('Original seed42 references must be the audited base and English-addition runs')
 if plan.get('smoke_policy')!='reuse_verified_completed_seed42_same_configuration':
  raise ValueError('Reuse the verified seed42 full-run hardware preflight; do not create duplicate smoke checkpoints')
 for run in plan['runs']:
  if run.get('dataset') not in ['base','en_plus'] or run.get('seed') not in [0,1] or run['id']!='replicate_'+run['dataset']+'_s'+str(run['seed']):
   raise ValueError('Unexpected replication dataset/seed/run ID')
  required=dict(model='FacebookAI/xlm-roberta-base',model_revision=REVISION,target='risk',variant='mixed',
    batch_size=1,accumulation=32,optimizer='adafactor',max_updates=1000,eval_every_updates=250,
    warmup_updates=100,learning_rate=2e-5,early_stopping_patience=0,save_steps=50,max_length=256,
    input_format='contents',context_policy='head_tail',window_overlap=64)
  if any(run.get(k)!=v for k,v in required.items()):raise ValueError('Seed stage changes a controlled training setting')
 return plan


def run_spec(plan,run_id):
 matches=[r for r in plan['runs'] if r['id']==run_id]
 if len(matches)!=1:raise ValueError('Select one of the four replication sidecar IDs')
 return matches[0]


def runtime_environment():
 import torch
 if not torch.cuda.is_available():raise ValueError('Use the existing Windows CUDA kernel; no CPU/fp16 substitution for this stage')
 env=dict(torch=torch.__version__,cuda_runtime=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
   compute_capability=list(torch.cuda.get_device_capability(0)),default_bf16_query=bool(torch.cuda.is_bf16_supported()),
   matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32))
 try:env['native_bf16']=bool(torch.cuda.is_bf16_supported(including_emulation=False))
 except TypeError:env['native_bf16']=None
 env['packages']={name:importlib.metadata.version(name) for name in ['transformers','accelerate','scikit-learn','numpy']}
 return env


def verify_environment(current,expected):
 keys=['torch','cuda_runtime','gpu','compute_capability','default_bf16_query','native_bf16','matmul_allow_tf32','cudnn_allow_tf32','packages']
 if any(current.get(k)!=expected.get(k) for k in keys):raise ValueError('CUDA/package/precision environment differs from the passed audit; keep the original working environment')
 if current.get('default_bf16_query') is not True or current.get('native_bf16') is not False:
  raise ValueError('Comparability requires the recorded BF16-autocast path with native_bf16=False; no silent fp16 switch')
 return current


def verify_stage(root,check_environment=True,require_seed42_weights=True):
 root=pathlib.Path(root).resolve();plan=stage_plan(root)
 if sha(root/'plan.json')!=FROZEN_PLAN_SHA or sha(root/'checksums.json')!=FROZEN_CHECKSUMS_SHA:
  raise ValueError('Original frozen plan/checksum ledger differs')
 for name,digest in FROZEN_SOURCES.items():
  if plan['frozen_sources'].get(name)!=digest or sha(root/name)!=digest:raise ValueError('Original frozen source differs: '+name)
 checks=load(root/'checksums.json')
 for name,digest in plan['dataset_sha256'].items():
  if name.startswith('/') or '..' in pathlib.PurePosixPath(name).parts or '\\' in name:raise ValueError('Unsafe sidecar dataset path')
  if checks.get(name)!=digest or sha(root/name)!=digest:raise ValueError('Original training/development data differs: '+name)
 audit_path=root/plan['precision_audit']['relative_path']
 if sha(audit_path)!=plan['precision_audit']['sha256']:raise ValueError('Passed precision-audit report differs')
 audit=load(audit_path)
 if (audit.get('status')!='COMPLETED_BF16_AGGREGATES_MATCH_LOGS' or audit.get('plan_sha256')!=FROZEN_PLAN_SHA
     or audit.get('audit_script_sha256')!=plan['precision_audit']['audit_script_sha256']):
  raise ValueError('A completed matching-precision audit is required before seed replication')
 for record in audit['runs'].values():
  if not record['bf16_vs_logged']['all_metrics_match_logged'] or not record['bf16_vs_logged']['all_aggregate_error_counts_match_logged']:
   raise ValueError('Precision audit has an unresolved aggregate mismatch')
 parent={r['id']:r for r in load(root/'plan.json')['runs']}
 for spec in plan['runs']:
  if spec['id'].startswith('replicate_base_'):
   if parent.get(spec['id'])!={k:v for k,v in spec.items() if k!='registered_in_parent_plan'}:
    raise ValueError('Reused original base replication ID changes its existing specification')
  elif spec['id'] in parent:raise ValueError('English-addition seed IDs must be explicit sidecar extensions')
 for dataset,reference in plan['seed42'].items():
  run_id=reference['id'];folder=root/'round3_results'/run_id
  expected=audit['runs'][run_id]
  for name,digest in reference['source_sha256'].items():
   if sha(folder/name)!=digest or expected['source_sha256'].get(name)!=digest:
    raise ValueError('Original audited seed42 metadata differs: '+run_id+'/'+name)
  run=load(folder/'run.json');summary=load(folder/'training_summary.json')
  if run.get('smoke') is not False or not summary.get('completed') or summary.get('global_step')!=1000 or run.get('seed')!=42:
   raise ValueError('Original seed42 endpoint is not the audited completed 1,000-update run')
  if require_seed42_weights and sha(weight_path(folder))!=reference['model_weights_sha256']:
   raise ValueError('Original audited seed42 weights differ')
 if check_environment:verify_environment(runtime_environment(),plan['environment'])
 return plan,audit


def weight_path(folder):
 for name in ['model.safetensors','pytorch_model.bin']:
  path=pathlib.Path(folder)/name
  if path.is_file():return path
 raise ValueError('Complete saved model weights are missing: '+str(folder))


def training_arguments(spec,output,smoke=False,resume=None):
 values=['train','--data','datasets/'+spec['dataset'],'--output',str(output),'--epochs','8']
 mapping={'variant':'variant','target':'target','model':'model','model_revision':'model-revision','seed':'seed',
 'max_length':'max-length','batch_size':'batch-size','accumulation':'accumulation','optimizer':'optimizer','save_steps':'save-steps',
 'input_format':'input-format','context_policy':'context-policy','window_overlap':'window-overlap','max_updates':'max-updates',
 'eval_every_updates':'eval-every-updates','warmup_updates':'warmup-updates','learning_rate':'learning-rate'}
 config=dict(spec)
 if smoke:config.update(max_updates=2,eval_every_updates=1,warmup_updates=0)
 for key,argument in mapping.items():values.extend(['--'+argument,str(config[key])])
 values.extend(['--eval-strategy','steps','--early-stopping-patience','0'])
 if smoke:values.append('--smoke')
 if resume:values.extend(['--resume',str(resume)])
 return values


def verify_run(root,spec,smoke=False):
 root=pathlib.Path(root);folder=root/('round3_replication_smoke' if smoke else 'round3_results')/spec['id']
 run=load(folder/'run.json');summary=load(folder/'training_summary.json');resource=load(folder/'training_resources.json')
 maximum=2 if smoke else 1000
 if run.get('smoke') is not smoke or summary.get('completed') is not True or summary.get('global_step')!=maximum:
  raise ValueError('Run is incomplete or mislabeled: '+spec['id'])
 expected=dict(spec)
 if smoke:expected.update(max_updates=2,eval_every_updates=1,warmup_updates=0)
 for key,value in expected.items():
  if key in ['id','group','dataset','registered_in_parent_plan']:continue
  if run.get(key)!=value:raise ValueError('Run differs from replication sidecar: '+key)
 if (run.get('classes')!=CLASSES or run.get('runner_script_sha256')!=FROZEN_SOURCES['train_transformer.py']
     or run.get('manifest_sha256')!=sha(root/'datasets'/spec['dataset']/'manifest.json')
     or run.get('requested_model_revision')!=REVISION):raise ValueError('Run class/model/source/data identity differs')
 schedule=frozen_schedule()
 if smoke:schedule.update(max_steps=2,eval_steps=1,save_steps=1,warmup_steps=0)
 if run.get('training_protocol')!=schedule or resource.get('training_precision')!='bf16':raise ValueError('Effective schedule/precision differs; do not substitute FP16')
 expected_packages=stage_plan(root)['environment'];packages=run.get('packages',{})
 if packages.get('torch')!=expected_packages['torch'] or any(packages.get(k)!=expected_packages['packages'][k] for k in ['transformers','accelerate','scikit-learn']):
  raise ValueError('Recorded run packages differ from the passed precision audit')
 if not smoke:
  if (summary.get('configured_max_updates')!=1000 or summary.get('actual_optimizer_updates')!=1000
      or summary.get('stopped_before_budget') is not False or summary.get('selection_unit')!='conversation'):
   raise ValueError('Full controlled update budget was not completed')
  logged=load(folder/'validation_metrics.json');history=load(folder/'training_log.json')
  evaluations={}
  for point in history:
   if 'eval_macro_f1' in point and point.get('step') not in evaluations:evaluations[point['step']]=point
  if sorted(evaluations)!=[250,500,750,1000]:raise ValueError('Checkpoint-selection opportunities differ')
  best=max(evaluations.values(),key=lambda row:row['eval_macro_f1'])
  if (suffix(summary.get('best_model_checkpoint'))!='checkpoint-'+str(best['step'])
      or not equal_number(summary.get('best_metric'),best['eval_macro_f1'])
      or any(not equal_number(logged.get(key),value) for key,value in best.items()
             if key.startswith('eval_') and key not in ['eval_runtime','eval_samples_per_second','eval_steps_per_second'])):
   raise ValueError('Restored validation does not match selected development checkpoint')
 return run,summary,resource


def latest_checkpoint(folder):
 candidates=[]
 for path in pathlib.Path(folder).glob('checkpoint-*'):
  label=path.name.removeprefix('checkpoint-')
  if not label.isdigit():continue
  if (all((path/name).is_file() for name in ['trainer_state.json','optimizer.pt','scheduler.pt'])
      and any((path/name).is_file() for name in ['model.safetensors','pytorch_model.bin'])):
   state=load(path/'trainer_state.json')
   if state.get('global_step')==int(label):candidates.append((int(label),path))
 if not candidates:raise ValueError('No complete recovery checkpoint exists; preserve and inspect the failed folder')
 return max(candidates)[1]


def frozen_launcher(root):
 path=pathlib.Path(root)/'gpu_launcher.py'
 if sha(path)!=FROZEN_SOURCES['gpu_launcher.py']:raise ValueError('Frozen GPU launcher differs')
 spec=importlib.util.spec_from_file_location('_round3_seed_frozen_launcher',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.run_logged


def launch_training(root,run_id,resume=False,launcher=None):
 root=pathlib.Path(root).resolve();plan,_=verify_stage(root);spec=run_spec(plan,run_id)
 if launcher is None:launcher=frozen_launcher(root)
 folder=root/'round3_results'/run_id
 if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
  verify_run(root,spec);print('Completed run retained:',run_id);return 'already_completed'
 if folder.exists():
  if not resume:raise ValueError('Existing run preserved. Inspect console.log and set only this run\'s RESUME switch True: '+run_id)
  run=load(folder/'run.json') if (folder/'run.json').is_file() else None
  if run is None or run.get('smoke') or run.get('seed')!=spec['seed'] or run.get('manifest_sha256')!=sha(root/'datasets'/spec['dataset']/'manifest.json'):
   raise ValueError('Interrupted folder identity is missing/foreign; inspect rather than deleting or restarting it')
  launcher('train_transformer.py',*training_arguments(spec,pathlib.Path('round3_results')/run_id,resume=latest_checkpoint(folder)),cwd=root)
  verify_run(root,spec);return 'resumed'
 if resume:raise ValueError('No interrupted full-run directory exists to resume')
 # Only the random seed changes. The passed audit and completed seed42 run
 # already establish hardware fit for these exact datasets/model/input shapes.
 # Leave any previous smoke directories untouched instead of saving duplicate
 # multi-GB smoke weights for each new seed.
 print('Hardware preflight reused from audited seed42:',spec['dataset'],
       '| free disk GiB:',round(shutil.disk_usage(root).free/1024**3,2))
 launcher('train_transformer.py',*training_arguments(spec,pathlib.Path('round3_results')/run_id),cwd=root)
 verify_run(root,spec);return 'trained'


def dev_rows(root,spec):
 dataset=pathlib.Path(root)/'datasets'/spec['dataset'];manifest=load(dataset/'manifest.json');result={}
 for part in DEV_NAMES:
  path=dataset/(part+'.jsonl')
  if sha(path)!=manifest['sha256'][path.name]:raise ValueError('Development data changed')
  rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
  if len({r['id'] for r in rows})!=len(rows) or any(type(r.get('label')) is not int or r['label'] not in [0,1,2] for r in rows):raise ValueError('Invalid development labels/IDs')
  result[part]=rows
 return result


def metric_values(parts,rows):
 def metrics(names):
  matrix=[[0]*3 for _ in range(3)]
  for name in names:
   records=parts[name];index={r['id']:r for r in records}
   if len(index)!=len(records) or set(index)!={r['id'] for r in rows[name]}:raise ValueError('Score IDs differ')
   for row in rows[name]:
    value=index[row['id']];logits=value.get('logits',[])
    if (value.get('family')!=row['family'] or type(value.get('label')) is not int or value['label']!=row['label'] or len(logits)!=3
        or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in logits)):raise ValueError('Invalid development score family/label/logits')
    prediction=max(range(3),key=lambda i:logits[i]);matrix[row['label']][prediction]+=1
  support=[sum(row) for row in matrix];predicted=[sum(row[i] for row in matrix) for i in range(3)]
  f1=sum(2*matrix[i][i]/(support[i]+predicted[i]) if support[i]+predicted[i] else 0. for i in range(3))/3
  miss=matrix[1][0]+matrix[2][0];false=matrix[0][1]+matrix[0][2];tn=matrix[0][0];tp=sum(matrix[i][j] for i in [1,2] for j in [1,2])
  binary=.5*((2*tp/(2*tp+false+miss) if 2*tp+false+miss else 0.)+(2*tn/(2*tn+false+miss) if 2*tn+false+miss else 0.))
  return dict(macro_f1=f1,binary_macro_f1=binary,accuracy=sum(matrix[i][i] for i in range(3))/sum(support),attack_misses=miss,
    legitimate_false_alarms=false,scam_recall=matrix[2][2]/support[2] if support[2] else 0.)
 result={}
 for names,prefix in [(DEV_NAMES,''),(['dev_en'],'en_'),(['dev_silver'],'kk_')]:result.update({prefix+k:v for k,v in metrics(names).items()})
 return result


def compare_logged(computed,logged):
 differences={key:computed[key]-logged['eval_'+key] for key in computed}
 return dict(all_metrics_match_logged=all(abs(value)<=1e-10 for value in differences.values()),differences=differences)


def score_export_verified(root,spec):
 root=pathlib.Path(root);run,summary,_=verify_run(root,spec);folder=root/'round3_results'/spec['id'];dest=folder/EXPORT_DIR
 metadata=load(dest/'EXPORT_MANIFEST.json')
 if (metadata.get('schema')!='round3-seed-development-exports-v1' or metadata.get('run_id')!=spec['id']
     or metadata.get('sidecar_sha256')!=sha(root/PLAN_NAME) or metadata.get('model_weights_sha256')!=sha(weight_path(folder))
     or metadata.get('best_model_checkpoint')!=summary['best_model_checkpoint'] or metadata.get('manifest_sha256')!=run['manifest_sha256']):
  raise ValueError('Existing development exports do not match selected model/sidecar; preserved for inspection')
 verify_environment(metadata['environment'],stage_plan(root)['environment'])
 if set(metadata.get('source_sha256',{}))!={name for name in ARTIFACTS if name.endswith('.json')}:
  raise ValueError('Export source fingerprints are incomplete')
 for name,digest in metadata['source_sha256'].items():
  if name not in ARTIFACTS or sha(folder/name)!=digest:raise ValueError('Export source record differs: '+name)
 rows=dev_rows(root,spec)
 for precision in ['fp32','bf16']:
  name='dev_scores_'+precision+'.json';path=dest/name
  if sha(path)!=metadata['output_sha256'].get(name):raise ValueError('Existing development score fingerprint differs')
  scores=load(path)
  if (scores.get('classes')!=CLASSES or scores.get('partition_selection')!='dev_only' or set(scores.get('partitions',{}))!=set(DEV_NAMES)
      or scores.get('model_weights_sha256')!=metadata['model_weights_sha256'] or scores.get('manifest_sha256')!=run['manifest_sha256']
      or scores.get('best_model_checkpoint')!=summary['best_model_checkpoint']):raise ValueError('Score model/data/partition identity differs')
  provenance=scores.get('precision_provenance',{})
  if (provenance.get('weights_dtype')!='float32' or provenance.get('forward')!=precision
      or provenance.get('bf16_autocast_enabled') is not (precision=='bf16') or provenance.get('native_bf16') is not False
      or any(scores.get(key)!=run[key] for key in ['input_format','context_policy','window_overlap'])):
   raise ValueError('Exported score precision/preprocessing provenance differs')
  computed=metric_values(scores['partitions'],rows)
  if computed!=metadata[precision+'_metrics']:raise ValueError('Export summary differs from score arithmetic')
 comparison=compare_logged(metadata['bf16_metrics'],load(folder/'validation_metrics.json'))
 if comparison!=metadata.get('bf16_vs_logged'):raise ValueError('BF16 reproduction summary differs from logged metrics')
 status='BF16_AGGREGATES_MATCH_LOGS' if comparison['all_metrics_match_logged'] else 'REPRODUCTION_MISMATCH'
 if metadata.get('status')!=status:raise ValueError('Export reproduction status differs from its arithmetic')
 return metadata


def export_in_process(root,run_id):
 """Child-only GPU inference; model weights remain FP32 for both forward modes."""
 root=pathlib.Path(root).resolve();plan,_=verify_stage(root);spec=run_spec(plan,run_id)
 run,summary,_=verify_run(root,spec);folder=root/'round3_results'/run_id;dest=folder/EXPORT_DIR
 if dest.exists():return score_export_verified(root,spec)
 sys.path.insert(0,str(root))
 for module_name in ['train_transformer','export_xlmr_scores']:
  old=sys.modules.get(module_name)
  if old is not None and pathlib.Path(old.__file__).resolve()!=root/(module_name+'.py'):raise ValueError('Use provided fresh child process; an unfrozen helper is already imported')
 exporter=importlib.import_module('export_xlmr_scores')
 import torch
 from transformers import AutoModelForSequenceClassification,AutoTokenizer,DataCollatorWithPadding
 weights_sha=sha(weight_path(folder));tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True)
 model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float32).float().to('cuda').eval()
 if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('Inference weights must remain FP32')
 rows=dev_rows(root,spec);collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
 temp=pathlib.Path(tempfile.mkdtemp(prefix='.seed-dev-',dir=str(folder)))
 metadata=dict(schema='round3-seed-development-exports-v1',run_id=run_id,sidecar_sha256=sha(root/PLAN_NAME),manifest_sha256=run['manifest_sha256'],
   model_weights_sha256=weights_sha,best_model_checkpoint=summary['best_model_checkpoint'],environment=runtime_environment(),output_sha256={},
   source_sha256={name:sha(folder/name) for name in ARTIFACTS if name.endswith('.json')})
 try:
  for precision in ['fp32','bf16']:
   parts={}
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
    for name in DEV_NAMES:
     logits=exporter.infer_logits(rows[name],tokenizer,model,run,'cuda',collator=collator,torch_module=torch)
     parts[name]=[dict(id=r['id'],family=r['family'],label=r['label'],logits=value) for r,value in zip(rows[name],logits)]
   scores=dict(classes=CLASSES,manifest_sha256=run['manifest_sha256'],model_weights_sha256=weights_sha,best_model_checkpoint=summary['best_model_checkpoint'],
     partition_selection='dev_only',input_format=run['input_format'],context_policy=run['context_policy'],window_overlap=run['window_overlap'],
     window_aggregation='mean logits per conversation',precision_provenance=dict(weights_dtype='float32',forward=precision,
       bf16_autocast_enabled=precision=='bf16',native_bf16=False,scope='Explicit forward path; native BF16 acceleration is not claimed.'),partitions=parts)
   filename='dev_scores_'+precision+'.json';write(temp/filename,scores);metadata['output_sha256'][filename]=sha(temp/filename)
   metadata[precision+'_metrics']=metric_values(parts,rows)
  metadata['bf16_vs_logged']=compare_logged(metadata['bf16_metrics'],load(folder/'validation_metrics.json'))
  metadata['status']='BF16_AGGREGATES_MATCH_LOGS' if metadata['bf16_vs_logged']['all_metrics_match_logged'] else 'REPRODUCTION_MISMATCH'
  write(temp/'EXPORT_MANIFEST.json',metadata)
  if dest.exists():raise ValueError('Export destination appeared; existing evidence preserved')
  temp.rename(dest)
 finally:
  if temp.exists():shutil.rmtree(temp)
 return metadata


def export_development(root,run_id,launcher=None):
 root=pathlib.Path(root).resolve();plan,_=verify_stage(root);spec=run_spec(plan,run_id);verify_run(root,spec)
 dest=root/'round3_results'/run_id/EXPORT_DIR
 if dest.exists():metadata=score_export_verified(root,spec)
 else:
  if launcher is None:launcher=frozen_launcher(root)
  launcher('replicate_round3.py','export-dev','--bundle',str(root),'--run',run_id,cwd=root)
  metadata=score_export_verified(root,spec)
 if metadata.get('status')!='BF16_AGGREGATES_MATCH_LOGS':raise ValueError('Saved BF16 development export does not reproduce logged aggregates; retain and inspect evidence before continuing')
 return metadata


def describe(values):
 return dict(n=len(values),mean=statistics.mean(values) if values else None,sample_sd=statistics.stdev(values) if len(values)>1 else None)


def summarize(root,save=True):
 root=pathlib.Path(root).resolve();plan,audit=verify_stage(root,check_environment=False,require_seed42_weights=False)
 entries=[]
 for dataset,reference in plan['seed42'].items():
  original=audit['runs'][reference['id']]
  entries.append(dict(id=reference['id'],dataset=dataset,seed=42,status='completed_existing_seed42',
   selection_bf16={key:original['logged_development_metrics'][key] for key in METRIC_KEYS},
   inference_fp32={key:original['fp32_metrics'][key] for key in METRIC_KEYS},audit_reference=plan['precision_audit']))
 for spec in plan['runs']:
  folder=root/'round3_results'/spec['id'];entry=dict(id=spec['id'],dataset=spec['dataset'],seed=spec['seed'],status='not_run')
  if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
   verify_run(root,spec);logged=load(folder/'validation_metrics.json');entry.update(status='completed',selection_bf16={key:logged['eval_'+key] for key in METRIC_KEYS})
   if (folder/EXPORT_DIR).exists():
    exported=score_export_verified(root,spec);entry.update(inference_fp32={key:exported['fp32_metrics'][key] for key in METRIC_KEYS},
      export_status=exported['status'],inference_bf16={key:exported['bf16_metrics'][key] for key in METRIC_KEYS})
  elif folder.exists():entry['status']='interrupted_or_failed'
  entries.append(entry)
 groups={}
 for dataset in ['base','en_plus']:
  selected=[entry for entry in entries if entry['dataset']==dataset]
  group=dict(expected_seeds=[42,0,1],selection_bf16={},inference_fp32={},missing_selection_seeds=[],missing_fp32_seeds=[])
  for scope in ['selection_bf16','inference_fp32']:
   observed=[entry for entry in selected if scope in entry]
   group['missing_selection_seeds' if scope=='selection_bf16' else 'missing_fp32_seeds']=[seed for seed in [42,0,1] if seed not in [entry['seed'] for entry in observed]]
   for metric in METRIC_KEYS:group[scope][metric]=describe([entry[scope][metric] for entry in observed])
  group['reproduction_mismatch_run_ids']=[entry['id'] for entry in selected
    if 'export_status' in entry and entry['export_status']!='BF16_AGGREGATES_MATCH_LOGS']
  group['verification_status']='unresolved_precision_reproduction_mismatch' if group['reproduction_mismatch_run_ids'] else 'no_returned_precision_mismatch'
  group['status']='complete_three_seeds' if not group['missing_selection_seeds'] and not group['missing_fp32_seeds'] else 'incomplete_seed_coverage'
  if group['status']=='complete_three_seeds' and group['reproduction_mismatch_run_ids']:
   group['status']='complete_seed_coverage_with_unresolved_precision_mismatch'
  groups[dataset]=group
 report=dict(schema='round3-seed-replication-summary-v1',sidecar_sha256=sha(root/PLAN_NAME),runs=entries,groups=groups,
  scope='All seeds retained; descriptive means/sample SD, not confidence intervals or independent holdout results.',
  stage_timing='The base versus English-addition seed stage was selected after the four-way development screen and passed precision audit; seed0/1 settings were frozen prospectively.',
  precision='Reported BF16 Trainer checkpoint-selection metrics and FP32 inference metrics are summarized separately; native BF16 support remains false.',
  resources='Returned resources from resumed executions describe the recorded final training segment, not reconstructed total-run wall time or peak memory.',
  missing='n<3 is incomplete, not three-seed evidence. No best-seed or test-based winner selection.',human_review='pending',fresh_holdout='pending')
 if save:write(root/'round3_replication_summary.json',report)
 return report


def export_results(root,destination=None):
 root=pathlib.Path(root).resolve();report=summarize(root);plan=stage_plan(root)
 destination=pathlib.Path(destination) if destination is not None else root/'round3_replication_results.zip'
 descriptor,name=tempfile.mkstemp(prefix='.'+destination.name+'.',suffix='.partial',dir=str(destination.parent));os.close(descriptor);temporary=pathlib.Path(name)
 try:
  with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as archive:
   for source,arcname in [(root/'plan.json','parent_plan.json'),(root/PLAN_NAME,PLAN_NAME),(root/'round3_replication_summary.json','summary.json'),
       (root/plan['precision_audit']['relative_path'],'seed42_precision_audit_reference.json')]:archive.write(source,arcname)
   for dataset,reference in plan['seed42'].items():
    for filename in ['run.json','training_summary.json','validation_metrics.json']:
     archive.write(root/'round3_results'/reference['id']/filename,'seed42/'+reference['id']+'/'+filename)
   for spec in plan['runs']:
    folder=root/'round3_results'/spec['id']
    for filename in ARTIFACTS:
     source=folder/filename
     if source.is_file():archive.write(source,spec['id']+'/'+filename)
    exports=folder/EXPORT_DIR
    if exports.exists():
     score_export_verified(root,spec)
     for filename in ['dev_scores_fp32.json','dev_scores_bf16.json','EXPORT_MANIFEST.json']:
      archive.write(exports/filename,spec['id']+'/'+filename)
  os.replace(temporary,destination)
 finally:temporary.unlink(missing_ok=True)
 print('Return compact seed results:',destination,'(no weights, raw conversations or test artifacts)')
 return destination


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('command',choices=['verify','train','export-dev','summarize','export'])
 parser.add_argument('--bundle',type=pathlib.Path,default=pathlib.Path.cwd());parser.add_argument('--run');parser.add_argument('--resume',action='store_true')
 args=parser.parse_args(argv)
 if args.command=='verify':verify_stage(args.bundle);print('Prospective seed stage verified; original BF16-autocast environment retained.')
 elif args.command=='train':
  if not args.run:parser.error('--run is required')
  launch_training(args.bundle,args.run,args.resume)
 elif args.command=='export-dev':
  if not args.run:parser.error('--run is required')
  result=export_in_process(args.bundle,args.run)
  if result['status']!='BF16_AGGREGATES_MATCH_LOGS':parser.exit(1,'Precision reproduction mismatch; preserve exports and inspect before continuing.\n')
 elif args.command=='summarize':print(json.dumps(summarize(args.bundle),indent=2))
 else:export_results(args.bundle)


if __name__=='__main__':main()
