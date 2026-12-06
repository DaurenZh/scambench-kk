"""Single additive role-tag context experiment on the original bilingual BASE.

Selected after the development-only seed screen. Original files stay immutable;
only input_format differs from data_base_s42. No test files are read.
"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import os
import pathlib
import shutil
import sys
import tempfile
import zipfile

PLAN_NAME='ROUND3_ROLE_CONTEXT_PLAN.json'
TOOLS_CHECKS='round3_role_context_tools_checksums.json'
RUN_ID='context_roles_base_s42'
REFERENCE_HELPER_SHA='5ccca2c72d21787efd3c97d95c3e40a97dc2828c82ae88b39fa7286de5f0ae4b'
EXPORT_DIR='role_dev_exports'
ARTIFACTS=['run.json','training_summary.json','training_resources.json','validation_metrics.json','training_log.json','console.log']


def load(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def write(path,value):pathlib.Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()


def reference_helper(root):
 path=pathlib.Path(root)/'replicate_round3.py'
 if sha(path)!=REFERENCE_HELPER_SHA:raise ValueError('Existing seed-stage helper differs; keep the verified version from notebook18')
 spec=importlib.util.spec_from_file_location('_round3_role_seed_reference',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module


def role_messages_text(row):
 messages=row.get('messages')
 if not isinstance(messages,list) or not messages:raise ValueError('Exact source messages are mandatory; never infer speaker boundaries from lines')
 parts=[]
 for message in messages:
  if (not isinstance(message,dict) or message.get('role') not in ['system','user','assistant','tool']
      or not isinstance(message.get('content'),str)):raise ValueError('Exact role/content strings are required')
  parts.append('['+message['role'].upper()+']\n'+message['content'])
 if '\n'.join(message['content'] for message in messages)!=row.get('text'):
  raise ValueError('Source message contents no longer reproduce the baseline text')
 return '\n'.join(parts)


def check_messages(root):
 counts={}
 for part in ['train_en','train_silver','dev_en','dev_silver']:
  count=0
  with (pathlib.Path(root)/'datasets/base'/(part+'.jsonl')).open(encoding='utf-8') as stream:
   for line in stream:
    row=json.loads(line);role_messages_text(row);count+=1
  counts[part]=count
 return counts


def verify_stage(root,check_environment=True,require_baseline_weights=True):
 root=pathlib.Path(root).resolve();plan=load(root/PLAN_NAME);checks=load(root/TOOLS_CHECKS)
 for name in [PLAN_NAME,'round3_role_context.py']:
  if checks.get(name)!=sha(root/name):raise ValueError('Role-stage sidecar/helper fingerprint differs')
 if plan.get('schema')!='round3-role-context-v1' or plan['run'].get('id')!=RUN_ID:
  raise ValueError('Unexpected role-context stage')
 helper=reference_helper(root)
 for name,digest in plan['seed_stage_source_sha256'].items():
  if sha(root/name)!=digest:raise ValueError('Existing seed-stage source/sidecar differs: '+name)
 previous,audit=helper.verify_stage(root,check_environment=check_environment,require_seed42_weights=False)
 if sha(root/'plan.json')!=plan['parent_plan_sha256']:raise ValueError('Original plan differs')
 baseline_spec=next(r for r in load(root/'plan.json')['runs'] if r['id']=='data_base_s42')
 expected=dict(baseline_spec,id=RUN_ID,group='context',input_format='role_tags')
 if plan['run']!=expected:raise ValueError('Only input_format may change from the predeclared seed42 BASE settings')
 for name,digest in plan['dataset_sha256'].items():
  if name.startswith('/') or '..' in pathlib.PurePosixPath(name).parts or '\\' in name:raise ValueError('Unsafe context dataset path')
  if sha(root/name)!=digest:raise ValueError('Original BASE training/development data differs: '+name)
 summary_path=root/plan['completed_replication']['relative_path']
 if sha(summary_path)!=plan['completed_replication']['sha256']:raise ValueError('Completed three-seed summary differs from the reviewed return')
 replication=load(summary_path)
 if replication.get('sidecar_sha256')!=sha(root/'ROUND3_REPLICATION_PLAN.json'):
  raise ValueError('Completed summary refers to a different seed sidecar')
 for dataset in ['base','en_plus']:
  group=replication['groups'][dataset]
  if (group.get('status')!='complete_three_seeds' or group.get('reproduction_mismatch_run_ids')
      or group.get('missing_selection_seeds') or group.get('missing_fp32_seeds')):
   raise ValueError('Resolve incomplete/mismatched seed evidence before the role-context stage')
  for scope in ['selection_bf16','inference_fp32']:
   for key in ['macro_f1','en_macro_f1','kk_macro_f1']:
    if group[scope][key].get('n')!=3:raise ValueError('Expected all three seeds in pooled/English/Kazakh summary')
 audit_path=root/plan['precision_audit']['relative_path']
 if sha(audit_path)!=plan['precision_audit']['sha256'] or audit.get('status')!='COMPLETED_BF16_AGGREGATES_MATCH_LOGS':
  raise ValueError('Passed baseline precision audit differs')
 base=root/'round3_results/data_base_s42'
 for name,digest in plan['baseline']['source_sha256'].items():
  if sha(base/name)!=digest:raise ValueError('Audited baseline metadata differs: '+name)
 if require_baseline_weights and sha(helper.weight_path(base))!=plan['baseline']['model_weights_sha256']:
  raise ValueError('Audited BASE seed42 weights differ')
 return plan,helper,check_messages(root)


def run_context(root,resume=False,launcher=None):
 root=pathlib.Path(root).resolve();plan,helper,counts=verify_stage(root);spec=plan['run']
 folder=root/'round3_results'/RUN_ID
 if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
  helper.verify_run(root,spec);print('Completed role-context run retained');return 'already_completed'
 if launcher is None:launcher=helper.frozen_launcher(root)
 output=pathlib.Path('round3_results')/RUN_ID
 if folder.exists():
  if not resume:raise ValueError('Existing role run preserved. Inspect console.log and set RESUME_CONTEXT=True only for interruption')
  if not (folder/'run.json').is_file():raise ValueError('Empty/failed folder preserved; run identity is missing, inspect before proceeding')
  old=load(folder/'run.json')
  if old.get('smoke') or old.get('input_format')!='role_tags' or old.get('seed')!=42:
   raise ValueError('Interrupted folder has a foreign identity; preserve and inspect it')
  arguments=helper.training_arguments(spec,output,resume=helper.latest_checkpoint(folder))
 else:
  if resume:raise ValueError('No interrupted context run exists to resume')
  arguments=helper.training_arguments(spec,output)
 print('Exact message boundaries verified:',counts)
 print('Audited BASE maximum input shapes reused as hardware preflight; no duplicate smoke weights.')
 launcher('train_transformer.py',*arguments,cwd=root)
 helper.verify_run(root,spec)
 return 'resumed' if resume else 'trained'


def verify_exports(root):
 root=pathlib.Path(root).resolve();plan,helper,_=verify_stage(root,check_environment=False,require_baseline_weights=False)
 spec=plan['run'];run,summary,_=helper.verify_run(root,spec);folder=root/'round3_results'/RUN_ID;dest=folder/EXPORT_DIR
 metadata=load(dest/'EXPORT_MANIFEST.json');rows=helper.dev_rows(root,spec)
 if (metadata.get('schema')!='round3-role-context-export-v1' or metadata.get('sidecar_sha256')!=sha(root/PLAN_NAME)
     or metadata.get('model_weights_sha256')!=sha(helper.weight_path(folder))
     or metadata.get('best_model_checkpoint')!=summary['best_model_checkpoint']
     or metadata.get('manifest_sha256')!=run['manifest_sha256']):raise ValueError('Existing context exports differ from selected model/data/sidecar; preserved')
 helper.verify_environment(metadata['environment'],plan['environment'])
 if set(metadata.get('source_sha256',{}))!={name for name in ARTIFACTS if name.endswith('.json')}:
  raise ValueError('Context export source fingerprints are incomplete')
 for name,digest in metadata['source_sha256'].items():
  if sha(folder/name)!=digest:raise ValueError('Context export source changed: '+name)
 for precision in ['fp32','bf16']:
  name='dev_scores_'+precision+'.json';path=dest/name
  if sha(path)!=metadata['output_sha256'].get(name):raise ValueError('Context score fingerprint differs')
  scores=load(path);provenance=scores.get('precision_provenance',{})
  if (scores.get('classes')!=helper.CLASSES or scores.get('partition_selection')!='dev_only' or set(scores.get('partitions',{}))!=set(helper.DEV_NAMES)
      or scores.get('model_weights_sha256')!=metadata['model_weights_sha256'] or scores.get('manifest_sha256')!=run['manifest_sha256']
      or scores.get('best_model_checkpoint')!=summary['best_model_checkpoint'] or scores.get('input_format')!='role_tags'
      or scores.get('context_policy')!='head_tail' or scores.get('window_overlap')!=64
      or provenance.get('weights_dtype')!='float32' or provenance.get('forward')!=precision
      or provenance.get('bf16_autocast_enabled') is not (precision=='bf16') or provenance.get('native_bf16') is not False):
   raise ValueError('Context score identity, role input or numerical path differs')
  computed=helper.metric_values(scores['partitions'],rows)
  if computed!=metadata[precision+'_metrics']:raise ValueError('Context score metric arithmetic differs')
 comparison=helper.compare_logged(metadata['bf16_metrics'],load(folder/'validation_metrics.json'))
 if comparison!=metadata.get('bf16_vs_logged'):raise ValueError('Context BF16/logged comparison differs')
 expected='BF16_AGGREGATES_MATCH_LOGS' if comparison['all_metrics_match_logged'] else 'REPRODUCTION_MISMATCH'
 if metadata.get('status')!=expected:raise ValueError('Context export status differs from recomputed comparison')
 return metadata


def export_in_process(root):
 root=pathlib.Path(root).resolve();plan,helper,_=verify_stage(root);spec=plan['run'];run,summary,_=helper.verify_run(root,spec)
 folder=root/'round3_results'/RUN_ID;dest=folder/EXPORT_DIR
 if dest.exists():return verify_exports(root)
 sys.path.insert(0,str(root))
 for module_name in ['train_transformer','export_xlmr_scores']:
  existing=sys.modules.get(module_name)
  if existing is not None and pathlib.Path(existing.__file__).resolve()!=root/(module_name+'.py'):
   raise ValueError('Use the provided fresh inference child; an unfrozen helper is already imported')
 exporter=importlib.import_module('export_xlmr_scores')
 import torch
 from transformers import AutoModelForSequenceClassification,AutoTokenizer,DataCollatorWithPadding
 model=AutoModelForSequenceClassification.from_pretrained(folder,local_files_only=True,torch_dtype=torch.float32).float().to('cuda').eval()
 if any(parameter.dtype!=torch.float32 for parameter in model.parameters()):raise ValueError('Saved inference weights must stay FP32')
 tokenizer=AutoTokenizer.from_pretrained(folder,local_files_only=True);collator=DataCollatorWithPadding(tokenizer,pad_to_multiple_of=8)
 rows=helper.dev_rows(root,spec);weight_sha=sha(helper.weight_path(folder));temp=pathlib.Path(tempfile.mkdtemp(prefix='.role-dev-',dir=str(folder)))
 metadata=dict(schema='round3-role-context-export-v1',sidecar_sha256=sha(root/PLAN_NAME),manifest_sha256=run['manifest_sha256'],
   model_weights_sha256=weight_sha,best_model_checkpoint=summary['best_model_checkpoint'],environment=helper.runtime_environment(),output_sha256={},
   source_sha256={name:sha(folder/name) for name in ARTIFACTS if name.endswith('.json')})
 try:
  for precision in ['fp32','bf16']:
   parts={}
   with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=precision=='bf16'):
    for name in helper.DEV_NAMES:
     # Saved run.input_format is role_tags. The frozen encoder serializes only
     # exact messages' role/content, never gold labels or future messages.
     logits=exporter.infer_logits(rows[name],tokenizer,model,run,'cuda',collator=collator,torch_module=torch)
     parts[name]=[dict(id=row['id'],family=row['family'],label=row['label'],logits=value) for row,value in zip(rows[name],logits)]
   scores=dict(classes=helper.CLASSES,manifest_sha256=run['manifest_sha256'],model_weights_sha256=weight_sha,
     best_model_checkpoint=summary['best_model_checkpoint'],partition_selection='dev_only',input_format='role_tags',context_policy='head_tail',window_overlap=64,
     window_aggregation='mean logits per conversation',precision_provenance=dict(weights_dtype='float32',forward=precision,
       bf16_autocast_enabled=precision=='bf16',native_bf16=False),partitions=parts)
   filename='dev_scores_'+precision+'.json';write(temp/filename,scores);metadata['output_sha256'][filename]=sha(temp/filename)
   metadata[precision+'_metrics']=helper.metric_values(parts,rows)
  metadata['bf16_vs_logged']=helper.compare_logged(metadata['bf16_metrics'],load(folder/'validation_metrics.json'))
  metadata['status']='BF16_AGGREGATES_MATCH_LOGS' if metadata['bf16_vs_logged']['all_metrics_match_logged'] else 'REPRODUCTION_MISMATCH'
  write(temp/'EXPORT_MANIFEST.json',metadata)
  if dest.exists():raise ValueError('Export folder appeared; existing context evidence preserved')
  temp.rename(dest)
 finally:
  if temp.exists():shutil.rmtree(temp)
 return metadata


def export_development(root,launcher=None):
 root=pathlib.Path(root).resolve();plan,helper,_=verify_stage(root);helper.verify_run(root,plan['run'])
 dest=root/'round3_results'/RUN_ID/EXPORT_DIR
 if not dest.exists():
  if launcher is None:launcher=helper.frozen_launcher(root)
  launcher('round3_role_context.py','export-dev','--bundle',str(root),cwd=root)
 metadata=verify_exports(root)
 if metadata['status']!='BF16_AGGREGATES_MATCH_LOGS':raise ValueError('Context BF16/logged mismatch retained; inspect before interpreting the result')
 return metadata


def summarize(root):
 root=pathlib.Path(root).resolve();plan,helper,_=verify_stage(root,check_environment=False,require_baseline_weights=False)
 audit=load(root/plan['precision_audit']['relative_path']);baseline=audit['runs']['data_base_s42']
 report=dict(schema='round3-role-context-summary-v1',sidecar_sha256=sha(root/PLAN_NAME),run_id=RUN_ID,status='not_run',
  scope='One development-selected seed42 role-format experiment. No independent test or robust/general superiority claim.',
  stage_timing='Selected after the three-seed development comparison; only future context-role input formatting is prospectively frozen.',
  baseline=dict(run_id='data_base_s42',selection_bf16=baseline['logged_development_metrics'],inference_fp32=baseline['fp32_metrics']),
  human_review='pending',fresh_holdout='pending')
 folder=root/'round3_results'/RUN_ID
 if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
  helper.verify_run(root,plan['run']);logged=load(folder/'validation_metrics.json')
  report.update(status='completed_waiting_dev_exports',selection_bf16={key:logged['eval_'+key] for key in helper.METRIC_KEYS})
  if (folder/EXPORT_DIR).exists():
   result=verify_exports(root);report.update(status=result['status'],inference_fp32=result['fp32_metrics'],inference_bf16=result['bf16_metrics'])
   report['context_minus_baseline']={scope:{key:report[scope][key]-report['baseline'][scope][key] for key in helper.METRIC_KEYS}
     for scope in ['selection_bf16','inference_fp32']}
 elif folder.exists():report['status']='interrupted_or_failed'
 write(root/'round3_role_context_summary.json',report);return report


def export_results(root):
 root=pathlib.Path(root).resolve();report=summarize(root);plan,helper,_=verify_stage(root,check_environment=False,require_baseline_weights=False)
 destination=root/'round3_role_context_results.zip';descriptor,name=tempfile.mkstemp(prefix='.role-context-',suffix='.partial',dir=str(root));os.close(descriptor);temp=pathlib.Path(name)
 try:
  with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
   for path,arcname in [(root/'plan.json','parent_plan.json'),(root/PLAN_NAME,PLAN_NAME),
     (root/'round3_role_context_summary.json','summary.json'),(root/plan['completed_replication']['relative_path'],'completed_replication_reference.json'),
     (root/plan['precision_audit']['relative_path'],'baseline_precision_audit_reference.json')]:archive.write(path,arcname)
   folder=root/'round3_results'/RUN_ID
   for name in ARTIFACTS:
    if (folder/name).is_file():archive.write(folder/name,RUN_ID+'/'+name)
   if (folder/EXPORT_DIR).exists():
    verify_exports(root)
    for name in ['dev_scores_fp32.json','dev_scores_bf16.json','EXPORT_MANIFEST.json']:
     archive.write(folder/EXPORT_DIR/name,RUN_ID+'/'+name)
  os.replace(temp,destination)
 finally:temp.unlink(missing_ok=True)
 print('Return:',destination,'(logs/development scores/references only; no weights or raw conversations)')
 return destination


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['verify','train','export-dev','summarize','export'])
 parser.add_argument('--bundle',type=pathlib.Path,default=pathlib.Path.cwd());parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv)
 if args.command=='verify':verify_stage(args.bundle);print('BASE role-context sidecar, message boundaries and original precision verified')
 elif args.command=='train':run_context(args.bundle,args.resume)
 elif args.command=='export-dev':
  report=export_in_process(args.bundle)
  if report['status']!='BF16_AGGREGATES_MATCH_LOGS':parser.exit(1,'Context numerical reproduction mismatch retained for inspection.\n')
 elif args.command=='summarize':print(json.dumps(summarize(args.bundle),indent=2))
 else:export_results(args.bundle)


if __name__=='__main__':main()
