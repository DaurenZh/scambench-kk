"""One BASE max512 experiment, gated by a real two-update CUDA memory smoke."""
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

PLAN_NAME='ROUND3_LONG_CONTEXT_PLAN.json'
TOOLS_CHECKS='round3_long_context_tools_checksums.json'
RUN_ID='context_long512_base_s42'
REFERENCE_HELPER_SHA='5ccca2c72d21787efd3c97d95c3e40a97dc2828c82ae88b39fa7286de5f0ae4b'
SMOKE_STATUS='round3_long_context_smoke_status.json'
SMOKE_AUDIT='SMOKE_INPUT_AUDIT.json'
EXPORT_DIR='long_dev_exports'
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
 if sha(path)!=REFERENCE_HELPER_SHA:raise ValueError('Keep the verified notebook18 helper unchanged')
 spec=importlib.util.spec_from_file_location('_round3_long_seed_reference',path)
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module


def verify_stage(root,check_environment=True,require_baseline_weights=True):
 root=pathlib.Path(root).resolve();plan=load(root/PLAN_NAME);checks=load(root/TOOLS_CHECKS)
 for name in [PLAN_NAME,'round3_long_context.py']:
  if checks.get(name)!=sha(root/name):raise ValueError('Long-stage sidecar/helper differs')
 if plan.get('schema')!='round3-long-context-v1' or plan['run'].get('id')!=RUN_ID:
  raise ValueError('Unexpected long-context stage')
 helper=reference_helper(root)
 for name,digest in plan['prior_stage_source_sha256'].items():
  if sha(root/name)!=digest:raise ValueError('Prior delivered stage differs: '+name)
 previous,audit=helper.verify_stage(root,check_environment=check_environment,require_seed42_weights=False)
 if sha(root/'plan.json')!=plan['parent_plan_sha256']:raise ValueError('Original parent plan differs')
 baseline=next(r for r in load(root/'plan.json')['runs'] if r['id']=='data_base_s42')
 if plan['run']!=dict(baseline,id=RUN_ID,group='context',max_length=512):
  raise ValueError('Only max_length512 may change from original contents-only BASE seed42')
 for name,digest in plan['dataset_sha256'].items():
  if name.startswith('/') or '..' in pathlib.PurePosixPath(name).parts or '\\' in name:raise ValueError('Unsafe dataset path')
  if sha(root/name)!=digest:raise ValueError('BASE training/development source differs')
 for name in ['completed_replication','completed_role']:
  record=plan[name]
  if sha(root/record['relative_path'])!=record['sha256']:raise ValueError('Completed prior result differs: '+name)
 role=load(root/plan['completed_role']['relative_path'])
 if (role.get('run_id')!='context_roles_base_s42' or role.get('status')!='BF16_AGGREGATES_MATCH_LOGS'
     or role.get('sidecar_sha256')!=sha(root/'ROUND3_ROLE_CONTEXT_PLAN.json')):
  raise ValueError('Passed completed role-format comparison is required')
 if sha(root/plan['precision_audit']['relative_path'])!=plan['precision_audit']['sha256']:
  raise ValueError('Audited baseline differs')
 folder=root/'round3_results/data_base_s42'
 for name,digest in plan['baseline']['source_sha256'].items():
  if sha(folder/name)!=digest:raise ValueError('Original BASE metadata differs: '+name)
 if require_baseline_weights and sha(helper.weight_path(folder))!=plan['baseline']['model_weights_sha256']:
  raise ValueError('Original BASE weights differ')
 return plan,helper


def smoke_folder(root):return pathlib.Path(root)/'round3_replication_smoke'/RUN_ID


def smoke_input_audit(root,plan):
 """Mirror the frozen smoke's longest-character32/16 row selection exactly."""
 from transformers import AutoTokenizer
 root=pathlib.Path(root);spec=plan['run'];data=root/'datasets/base'
 tokenizer=AutoTokenizer.from_pretrained(spec['model'],revision=spec['model_revision'],local_files_only=True)
 special=tokenizer.num_special_tokens_to_add(pair=False)
 result=dict(schema='round3-long-smoke-input-v1',max_length=512,special_tokens=special,
             scope='Tokenizer-only shape check of the exact frozen smoke row selection; no predictions.',parts={})
 for name,parts,number in [('train',['train_en','train_silver'],32),('dev',['dev_en','dev_silver'],16)]:
  rows=[json.loads(line) for part in parts for line in (data/(part+'.jsonl')).read_text(encoding='utf-8').splitlines()]
  selected=sorted(rows,key=lambda row:len(row['text']),reverse=True)[:number]
  lengths=[len(ids) for ids in tokenizer([row['text'] for row in selected],add_special_tokens=False,truncation=False,verbose=False)['input_ids']]
  result['parts'][name]=dict(rows=len(selected),max_text_tokens=max(lengths),
    inputs_at_512=sum(length+special>=512 for length in lengths),max_encoded_length=min(max(lengths)+special,512))
  if result['parts'][name]['max_encoded_length']!=512:raise ValueError('Smoke must actually exercise capped512 inputs in both training and validation')
 return result


def verify_smoke(root,plan,helper):
 folder=smoke_folder(root);run,summary,resource=helper.verify_run(root,plan['run'],smoke=True)
 record=load(pathlib.Path(root)/SMOKE_STATUS)
 if (record.get('status')!='PASSED' or record.get('sidecar_sha256')!=sha(pathlib.Path(root)/PLAN_NAME)
     or record.get('input_audit_sha256')!=sha(folder/SMOKE_AUDIT)):
  raise ValueError('A verified completed512 smoke is required before full training')
 checked=load(folder/SMOKE_AUDIT)
 if checked.get('max_length')!=512 or any(checked['parts'][name].get('max_encoded_length')!=512 for name in ['train','dev']):
  raise ValueError('Smoke did not exercise512 training/validation inputs')
 history=load(folder/'training_log.json')
 if {point['step'] for point in history if 'eval_macro_f1' in point}!={1,2}:
  raise ValueError('Both smoke optimizer updates must include validation')
 if run.get('train_rows')!=32 or run.get('dev_rows')!=16:raise ValueError('Unexpected frozen smoke selection')
 return record


def run_smoke(root,launcher=None):
 root=pathlib.Path(root).resolve();plan,helper=verify_stage(root);folder=smoke_folder(root)
 if folder.exists():
  if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
   verify_smoke(root,plan,helper);print('Completed512 smoke retained');return True
  previous=load(root/SMOKE_STATUS) if (root/SMOKE_STATUS).is_file() else {}
  if previous.get('status') not in ['FAILED_OOM','FAILED','INTERRUPTED']:
   write(root/SMOKE_STATUS,dict(schema='round3-long-smoke-status-v1',sidecar_sha256=sha(root/PLAN_NAME),status='INCOMPLETE_PRESERVED',full_training_allowed=False))
  print('Incomplete/failed512 smoke preserved. Return the compact result ZIP; do not start full training.')
  return False
 checked=smoke_input_audit(root,plan);folder.mkdir(parents=True)
 write(folder/SMOKE_AUDIT,checked)
 record=dict(schema='round3-long-smoke-status-v1',sidecar_sha256=sha(root/PLAN_NAME),executed_stage_helper_sha256=sha(root/'round3_long_context.py'),status='RUNNING',
   input_audit_sha256=sha(folder/SMOKE_AUDIT),full_training_allowed=False,
   fallback='None: precision, batch, input policy and budget are never changed after failure.')
 write(root/SMOKE_STATUS,record)
 if launcher is None:launcher=helper.frozen_launcher(root)
 try:
  launcher('train_transformer.py',*helper.training_arguments(plan['run'],pathlib.Path('round3_replication_smoke')/RUN_ID,smoke=True),cwd=root)
  helper.verify_run(root,plan['run'],smoke=True)
  record.update(status='PASSED',full_training_allowed=True);write(root/SMOKE_STATUS,record)
  verify_smoke(root,plan,helper);return True
 except BaseException as error:
  text=(folder/'console.log').read_text(encoding='utf-8',errors='replace') if (folder/'console.log').is_file() else ''
  lower=(str(error)+'\n'+text).lower()
  oom=any(term in lower for term in ['out of memory','outofmemoryerror','cuda_error_out_of_memory'])
  record.update(status='FAILED_OOM' if oom else 'INTERRUPTED' if isinstance(error,KeyboardInterrupt) else 'FAILED',full_training_allowed=False,
    exception_type=type(error).__name__,scope='Failed smoke evidence preserved; no model setting or fallback was changed.')
  write(root/SMOKE_STATUS,record)
  if isinstance(error,(KeyboardInterrupt,SystemExit)):raise
  print(record['status']+': full training stopped. Run the final package cell and return its ZIP.')
  return False


def train_context(root,resume=False,launcher=None):
 root=pathlib.Path(root).resolve();plan,helper=verify_stage(root);verify_smoke(root,plan,helper)
 spec=plan['run'];folder=root/'round3_results'/RUN_ID
 if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
  helper.verify_run(root,spec);print('Completed max512 run retained');return 'already_completed'
 if folder.exists():
  if not resume:raise ValueError('Existing full run preserved; inspect console.log before setting RESUME_LONG=True')
  old=load(folder/'run.json')
  if old.get('smoke') or old.get('max_length')!=512 or old.get('input_format')!='contents' or old.get('seed')!=42:
   raise ValueError('Interrupted run has a foreign identity')
  checkpoint=helper.latest_checkpoint(folder)
 else:
  if resume:raise ValueError('No interrupted full run exists to resume')
  checkpoint=None
 if launcher is None:launcher=helper.frozen_launcher(root)
 launcher('train_transformer.py',*helper.training_arguments(spec,pathlib.Path('round3_results')/RUN_ID,resume=checkpoint),cwd=root)
 helper.verify_run(root,spec);return 'resumed' if resume else 'trained'


def export_adapter(root,plan,helper):
 """Reuse the pinned seed helper's generic, run-policy-aware score exporter.

 The module is a private importlib instance. Its stage hooks point at this new
 sidecar; no frozen source/module shared with notebook18 is edited or replaced.
 """
 helper.PLAN_NAME=PLAN_NAME;helper.EXPORT_DIR=EXPORT_DIR
 helper.stage_plan=lambda location:plan
 helper.verify_stage=lambda location,**kwargs:(verify_stage(location,**{
   'check_environment':kwargs.get('check_environment',True),
   'require_baseline_weights':kwargs.get('require_seed42_weights',True)})[0],None)
 helper.run_spec=lambda ignored,run_id:plan['run'] if run_id==RUN_ID else (_ for _ in ()).throw(ValueError('Wrong long-context run ID'))
 return helper


def export_in_process(root):
 root=pathlib.Path(root).resolve();plan,helper=verify_stage(root);verify_smoke(root,plan,helper)
 adapter=export_adapter(root,plan,helper)
 result=adapter.export_in_process(root,RUN_ID)
 result.update(executed_stage_helper_sha256=sha(root/'round3_long_context.py'),frozen_export_helper_sha256=REFERENCE_HELPER_SHA)
 write(root/'round3_results'/RUN_ID/EXPORT_DIR/'EXPORT_MANIFEST.json',result)
 return result


def verify_exports(root):
 plan,helper=verify_stage(root,check_environment=False,require_baseline_weights=False)
 adapter=export_adapter(root,plan,helper)
 result=adapter.score_export_verified(root,plan['run'])
 if result.get('executed_stage_helper_sha256')!=sha(pathlib.Path(root)/'round3_long_context.py') or result.get('frozen_export_helper_sha256')!=REFERENCE_HELPER_SHA:
  raise ValueError('Executed stage/export helper provenance differs')
 return result


def export_development(root,launcher=None):
 root=pathlib.Path(root).resolve();plan,helper=verify_stage(root);verify_smoke(root,plan,helper);helper.verify_run(root,plan['run'])
 dest=root/'round3_results'/RUN_ID/EXPORT_DIR
 if not dest.exists():
  if launcher is None:launcher=helper.frozen_launcher(root)
  launcher('round3_long_context.py','export-dev','--bundle',str(root),cwd=root)
 metadata=verify_exports(root)
 if metadata['status']!='BF16_AGGREGATES_MATCH_LOGS':raise ValueError('BF16 mismatch retained; inspect before interpretation')
 return metadata


def summarize(root):
 root=pathlib.Path(root).resolve();plan,helper=verify_stage(root,check_environment=False,require_baseline_weights=False)
 audit=load(root/plan['precision_audit']['relative_path'])['runs']['data_base_s42']
 report=dict(schema='round3-long-context-summary-v1',sidecar_sha256=sha(root/PLAN_NAME),run_id=RUN_ID,status='not_run',
   scope='One selected development seed; max512 still omits middle text beyond510 content tokens. Matched updates do not match tokens/FLOPs/runtime.',
   baseline=dict(run_id='data_base_s42',selection_bf16=audit['logged_development_metrics'],inference_fp32=audit['fp32_metrics']),
   smoke=load(root/SMOKE_STATUS) if (root/SMOKE_STATUS).is_file() else dict(status='not_run'),human_review='pending',fresh_holdout='pending')
 folder=root/'round3_results'/RUN_ID
 if (folder/'training_summary.json').is_file() and load(folder/'training_summary.json').get('completed'):
  helper.verify_run(root,plan['run']);logged=load(folder/'validation_metrics.json')
  report.update(status='completed_waiting_dev_exports',selection_bf16={key:logged['eval_'+key] for key in helper.METRIC_KEYS})
  if (folder/EXPORT_DIR).exists():
   metadata=verify_exports(root);report.update(status=metadata['status'],inference_fp32=metadata['fp32_metrics'],inference_bf16=metadata['bf16_metrics'])
   report['long_minus_baseline']={scope:{key:report[scope][key]-report['baseline'][scope][key] for key in helper.METRIC_KEYS} for scope in ['selection_bf16','inference_fp32']}
 elif folder.exists():report['status']='interrupted_or_failed'
 elif report['smoke']['status'] in ['FAILED_OOM','FAILED','INTERRUPTED','INCOMPLETE_PRESERVED']:report['status']='smoke_failed_no_full_training'
 write(root/'round3_long_context_summary.json',report);return report


def export_results(root):
 root=pathlib.Path(root).resolve();report=summarize(root);plan,helper=verify_stage(root,check_environment=False,require_baseline_weights=False)
 dest=root/'round3_long_context_results.zip';descriptor,name=tempfile.mkstemp(prefix='.long-context-',suffix='.partial',dir=str(root));os.close(descriptor);temp=pathlib.Path(name)
 try:
  with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as archive:
   sources=[('plan.json','parent_plan.json'),(PLAN_NAME,PLAN_NAME),('round3_long_context_summary.json','summary.json'),
    (plan['completed_role']['relative_path'],'completed_role_reference.json'),(plan['completed_replication']['relative_path'],'completed_replication_reference.json'),
    (plan['precision_audit']['relative_path'],'baseline_precision_audit_reference.json'),('ROUND3_ROLE_CONTEXT_PLAN.json','role_parent_plan.json')]
   if (root/SMOKE_STATUS).is_file():sources.append((SMOKE_STATUS,'smoke_status.json'))
   for source,arcname in sources:archive.write(root/source,arcname)
   for folder,arcroot,names in [(smoke_folder(root),'smoke',ARTIFACTS+[SMOKE_AUDIT]),(root/'round3_results'/RUN_ID,RUN_ID,ARTIFACTS)]:
    for name in names:
     if (folder/name).is_file():archive.write(folder/name,arcroot+'/'+name)
   folder=root/'round3_results'/RUN_ID/EXPORT_DIR
   if folder.exists():
    verify_exports(root)
    for name in ['dev_scores_fp32.json','dev_scores_bf16.json','EXPORT_MANIFEST.json']:archive.write(folder/name,RUN_ID+'/'+name)
  os.replace(temp,dest)
 finally:temp.unlink(missing_ok=True)
 print('Return:',dest,'(including failed smoke evidence if applicable; no weights or raw text)');return dest


def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['verify','smoke','train','export-dev','summarize','export'])
 parser.add_argument('--bundle',type=pathlib.Path,default=pathlib.Path.cwd());parser.add_argument('--resume',action='store_true');args=parser.parse_args(argv)
 if args.command=='verify':verify_stage(args.bundle);print('Original settings and completed evidence verified;512 fit remains untested')
 elif args.command=='smoke':run_smoke(args.bundle)
 elif args.command=='train':train_context(args.bundle,args.resume)
 elif args.command=='export-dev':export_in_process(args.bundle)
 elif args.command=='summarize':print(json.dumps(summarize(args.bundle),indent=2))
 else:export_results(args.bundle)


if __name__=='__main__':main()
