"""Prepare the single contents-only BASE max512 experiment with an OOM-safe gate."""
import argparse
import json
import pathlib
import shutil
import zipfile
from round3_long_context import PLAN_NAME,TOOLS_CHECKS,RUN_ID,REFERENCE_HELPER_SHA,load,sha

ROOT=pathlib.Path(__file__).resolve().parents[1]


def context_plan(bundle,role_return,seed_tools,role_tools):
 bundle=pathlib.Path(bundle);role_return=pathlib.Path(role_return);seed_tools=pathlib.Path(seed_tools);role_tools=pathlib.Path(role_tools)
 old=load(seed_tools/'ROUND3_REPLICATION_PLAN.json');role=load(role_return/'summary.json')
 if sha(seed_tools/'replicate_round3.py')!=REFERENCE_HELPER_SHA:raise ValueError('Original seed helper differs')
 if sha(bundle/'plan.json')!=old['parent_plan_sha256']:raise ValueError('Original parent plan differs')
 for name,digest in old['frozen_sources'].items():
  if sha(bundle/name)!=digest:raise ValueError('Frozen source differs: '+name)
 if (role.get('run_id')!='context_roles_base_s42' or role.get('status')!='BF16_AGGREGATES_MATCH_LOGS'
     or role.get('sidecar_sha256')!=sha(role_tools/'ROUND3_ROLE_CONTEXT_PLAN.json')):
  raise ValueError('Verified completed role-format result required')
 if (role_return/'ROUND3_ROLE_CONTEXT_PLAN.json').read_bytes()!=(role_tools/'ROUND3_ROLE_CONTEXT_PLAN.json').read_bytes():
  raise ValueError('Returned role sidecar differs from delivered sidecar')
 roleplan=load(role_tools/'ROUND3_ROLE_CONTEXT_PLAN.json')
 if sha(role_return/'completed_replication_reference.json')!=roleplan['completed_replication']['sha256']:
  raise ValueError('Completed three-seed evidence differs')
 auditpath=bundle/old['precision_audit']['relative_path'];audit=load(auditpath)
 if sha(auditpath)!=old['precision_audit']['sha256'] or audit.get('status')!='COMPLETED_BF16_AGGREGATES_MATCH_LOGS':
  raise ValueError('Passed precision audit differs')
 baseline=next(r for r in load(bundle/'plan.json')['runs'] if r['id']=='data_base_s42')
 data={name:digest for name,digest in old['dataset_sha256'].items() if name.startswith('datasets/base/')}
 for name,digest in data.items():
  if sha(bundle/name)!=digest:raise ValueError('BASE data differs: '+name)
 return dict(schema='round3-long-context-v1',parent_plan_sha256=sha(bundle/'plan.json'),run=dict(baseline,id=RUN_ID,group='context',max_length=512),
   only_changed_training_setting=dict(max_length=dict(baseline=256,context=512)),
   baseline=dict(id='data_base_s42',model_weights_sha256=audit['runs']['data_base_s42']['model_weights_sha256'],source_sha256=audit['runs']['data_base_s42']['source_sha256']),
   dataset_sha256=data,environment=old['environment'],precision_audit=old['precision_audit'],
   prior_stage_source_sha256={**{name:sha(seed_tools/name) for name in ['replicate_round3.py','ROUND3_REPLICATION_PLAN.json','round3_replication_tools_checksums.json']},
     **{name:sha(role_tools/name) for name in ['round3_role_context.py','ROUND3_ROLE_CONTEXT_PLAN.json','round3_role_context_tools_checksums.json']}},
   completed_role=dict(relative_path='round3_role_context_summary.json',sha256=sha(role_return/'summary.json')),
   completed_replication=dict(relative_path='round3_replication_summary.json',sha256=sha(role_return/'completed_replication_reference.json')),
   smoke=dict(required=True,optimizer_updates=2,longest_character_train_rows=32,longest_character_dev_rows=16,validation_updates=[1,2],
     output='round3_replication_smoke/'+RUN_ID,cap512_training_and_validation_required=True,
     on_failure='Preserve logs/checkpoints/status and return compact failed-smoke ZIP. Do not train, change batch/precision, or substitute windows.'),
   timing='Prepared after development-only three-seed data comparison and negative one-seed role-format comparison. New max512 setting is frozen before execution; not confirmatory preregistration.',
   rationale='Test retained context with contents-only head+tail; speaker tags remain off. Role losses were not confined to newly truncated examples, so truncation is not an established explanation.',
   scope='Same bilingual BASE, seed42, BF16 autocast, batch1/accumulation32, 1000updates/warmup100/selection250; only max_length changes256->512.',
   memory='Max256 allocated about3619MiB and reserved3846MiB on a4GB GPU. Max512 fit is UNKNOWN; actual long-input CUDA smoke must pass before full training.',
   interpretation='Max512 still retains head+tail and can omit the middle. Equal optimizer updates do not match tokens, FLOPs, wall time or retained evidence. Single development-selected seed, no test evidence.',
   deferred_parent_run='Original context_long512_s42 on BOTH remains deferred; this BASE-sidecar run is a separate extension.',
   human_review='pending',fresh_holdout='pending')


def notebook():
 def markdown(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
 def code(text):return dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[])
 cells=[markdown('''# One BASE contents-only max512 experiment
Only maximum input length changes from256 to512 versus the original bilingual BASE seed42 run. Roles stay OFF. Same frozen runner, seed, BF16 environment and1,000-update schedule.
The4GB card is already close to capacity at256. A real two-update long-input smoke must pass; an OOM is a recorded resource result and stops full training. No precision/batch/window fallback occurs.
This stage was selected after development comparisons. Max512 still uses head+tail and omits long middle text; equal updates do not equal tokens, FLOPs or runtime.
'''),code('''import pathlib,json,hashlib,sys
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open from the ORIGINAL Windows round3 bundle root'
checks=json.loads((ROOT/'round3_long_context_tools_checksums.json').read_text())
for name,digest in checks.items():
    if name.endswith('.ipynb'):
        continue
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
from round3_long_context import verify_stage,run_smoke,train_context,export_development,export_results,summarize
plan,helper=verify_stage(ROOT)
print('Kernel:',sys.executable)
print('Only change:',plan['only_changed_training_setting'])
print('512 CUDA fit remains untested; no native BF16 acceleration is claimed.')
'''),markdown('''## Required512 smoke
This exercises the frozen runner's longest32training/16development inputs for two optimizer updates and validation at both updates. A tokenizer check verifies that both phases contain capped512-token inputs.
If it fails, continue to the final package cell and return its ZIP; training and inference cells skip. Failed evidence is kept, and settings are never changed automatically.
'''),code('''SMOKE_PASSED=run_smoke(ROOT)
print('Full training allowed:',SMOKE_PASSED)
'''),markdown('''## Full1,000-update run, only after passed smoke
Set RESUME_LONG=True only for an interrupted FULL run after inspecting console.log. Completed full runs are verified/skipped. Smoke checkpoints cannot resume full training.
'''),code('''RESUME_LONG=False
if SMOKE_PASSED:
    train_context(ROOT,resume=RESUME_LONG)
else:
    print('No full training:512 smoke did not pass. Package the recorded failure below.')
'''),markdown('''## Development exports, only after completed training
Both numerical paths use the saved contents/max512 policy. BF16 aggregates must match logged validation; FP32 is retained separately. No historical test files are read.
'''),code('''if SMOKE_PASSED:
    export_development(ROOT)
else:
    print('No model inference after failed smoke.')
'''),code('''report=summarize(ROOT)
print(json.dumps(report,indent=2))
archive=export_results(ROOT)
print('Return:',archive.resolve())
print('Failed smoke is useful resource evidence; a successful single-seed dev run is exploratory.')
''')]
 for i,cell in enumerate(cells):cell['id']='long-context-'+str(i)
 return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python3 (existing CUDA kernel)','language':'python','name':'python3'}},cells=cells)


def prepare(out,bundle,role_return,seed_tools,role_tools):
 out=pathlib.Path(out);archive=out.with_suffix('.zip')
 if out.exists() or archive.exists():raise ValueError('Choose a new long-context tools destination')
 plan=context_plan(bundle,role_return,seed_tools,role_tools);out.mkdir(parents=True)
 shutil.copy2(ROOT/'scripts/round3_long_context.py',out/'round3_long_context.py')
 (out/PLAN_NAME).write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'20_round3_long_context.ipynb').write_text(json.dumps(notebook(),ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'ROUND3_LONG_CONTEXT_START.txt').write_text('''ROUND3 — SINGLE CONTENTS-ONLY BASE MAX512 EXPERIMENT
1. Extract these FIVE unique files into the ORIGINAL Windows bundle root.
   Keep notebook18/19 helpers, sidecars, original datasets/source and completed BASE weights.
   Keep round3_replication_summary.json and round3_role_context_summary.json from completed stages.
2. Open20_round3_long_context.ipynb in the EXISTING working CUDA kernel. No installation.
3. Run preflight and REQUIRED2-update long-input smoke. Tokenizer check confirms that
   both training and validation exercise capped512 inputs. The GPU's512 fit is UNKNOWN.
   BF16 behavior, batch1/accumulation32 and all other frozen settings remain unchanged.
4. If smoke fails/OOMs, full training and inference skip. Run the final package cell
   and return round3_long_context_results.zip with failure logs/status. Do not rerun
   into the failed folder, change settings or use its checkpoints for full training.
5. If smoke passes, run the new context_long512_base_s42 for1,000updates. Only maximum
   length changes256->512 versus existing contents-only BASE seed42; roles remain OFF.
   Completed runs are verified/skipped; RESUME_LONG=True is only for an interrupted
   full run with a complete same-run checkpoint. No smoke-to-full resume.
6. Export development FP32/BF16 scores and package. BF16 must reproduce validation.
   Return round3_long_context_results.zip; keep weights/checkpoints on Windows.
7. The old original-plan context_long512_s42 targets BOTH and stays deferred. No
   original plan/source is rewritten. Max512 still omits middle content, and equal
   updates do not match tokens/FLOPs/time. One selected dev seed is exploratory.
8. This can take longer than the prior91-minute max256 execution. Runtime/peak memory
   are recorded; native BF16 acceleration is not claimed. Human review and fresh gold
   remain pending. No old ModelB/UI/test evaluation is changed.
''',encoding='utf-8')
 checks={p.name:sha(p) for p in sorted(out.iterdir())}
 (out/TOOLS_CHECKS).write_text(json.dumps(checks,indent=2),encoding='utf-8')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(out.iterdir()):z.write(p,p.name)
 return archive


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle')
 parser.add_argument('--role-return',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle/round3_role_context_results')
 parser.add_argument('--seed-tools',type=pathlib.Path,default=ROOT/'data/round3_replication_tools')
 parser.add_argument('--role-tools',type=pathlib.Path,default=ROOT/'data/round3_role_context_tools')
 parser.add_argument('--out',type=pathlib.Path,default=ROOT/'data/round3_long_context_tools');args=parser.parse_args()
 archive=prepare(args.out,args.bundle,args.role_return,args.seed_tools,args.role_tools)
 print(archive,'SHA256',sha(archive))


if __name__=='__main__':main()
