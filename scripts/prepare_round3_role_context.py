"""Prepare one additive role-format experiment after development seed replication."""
import argparse
import copy
import json
import pathlib
import shutil
import zipfile
from round3_role_context import PLAN_NAME,TOOLS_CHECKS,RUN_ID,REFERENCE_HELPER_SHA,load,sha,check_messages

ROOT=pathlib.Path(__file__).resolve().parents[1]


def context_plan(bundle,replication_return,seed_tools):
 bundle=pathlib.Path(bundle);replication_return=pathlib.Path(replication_return);seed_tools=pathlib.Path(seed_tools)
 old=load(seed_tools/'ROUND3_REPLICATION_PLAN.json');parent=load(bundle/'plan.json')
 if sha(bundle/'plan.json')!=old['parent_plan_sha256']:raise ValueError('Original parent plan differs')
 if sha(seed_tools/'replicate_round3.py')!=REFERENCE_HELPER_SHA:raise ValueError('Expected the verified original seed-stage helper')
 for name,digest in old['frozen_sources'].items():
  if sha(bundle/name)!=digest:raise ValueError('Original frozen source differs: '+name)
 summary=load(replication_return/'summary.json')
 if summary.get('sidecar_sha256')!=sha(seed_tools/'ROUND3_REPLICATION_PLAN.json'):
  raise ValueError('Completed replication summary refers to a different sidecar')
 for dataset in ['base','en_plus']:
  group=summary['groups'][dataset]
  if (group.get('status')!='complete_three_seeds' or group.get('missing_selection_seeds') or group.get('missing_fp32_seeds')
      or group.get('reproduction_mismatch_run_ids')):raise ValueError('Complete and verify all three seeds before this context amendment')
 audit_path=bundle/old['precision_audit']['relative_path'];audit=load(audit_path)
 if sha(audit_path)!=old['precision_audit']['sha256'] or audit.get('status')!='COMPLETED_BF16_AGGREGATES_MATCH_LOGS':
  raise ValueError('Passed precision audit differs')
 baseline=next(r for r in parent['runs'] if r['id']=='data_base_s42')
 run=copy.deepcopy(baseline);run.update(id=RUN_ID,group='context',input_format='role_tags')
 reference=audit['runs']['data_base_s42'];datasets={name:digest for name,digest in old['dataset_sha256'].items() if name.startswith('datasets/base/')}
 for name,digest in datasets.items():
  if sha(bundle/name)!=digest:raise ValueError('BASE source data changed: '+name)
 counts=check_messages(bundle)
 return dict(schema='round3-role-context-v1',parent_plan_sha256=sha(bundle/'plan.json'),run=run,
   only_changed_training_setting=dict(input_format=dict(baseline='contents',context='role_tags')),
   baseline=dict(id='data_base_s42',model_weights_sha256=reference['model_weights_sha256'],source_sha256=reference['source_sha256']),
   seed_stage_source_sha256={name:sha(seed_tools/name) for name in ['replicate_round3.py','ROUND3_REPLICATION_PLAN.json','round3_replication_tools_checksums.json']},
   dataset_sha256=datasets,completed_replication=dict(relative_path='round3_replication_summary.json',sha256=sha(replication_return/'summary.json')),
   precision_audit=old['precision_audit'],environment=old['environment'],exact_message_counts=counts,
   timing='This single future role-context run is frozen after the development-only three-seed comparison; it is not a preregistered confirmatory or test-selected result.',
   scope='Bilingual BASE, seed42, maximum256 head+tail, 1000 updates/warmup100/evaluation250; only role input formatting changes.',
   deferred_parent_run='Original context_roles_s42 on the BOTH dataset remains in the original plan and is deferred; it is not silently substituted.',
   preflight='Reuse audited seed42 maximum-input hardware fit for the same model/batch/sequence cap; no duplicate smoke weights.',
   roles='Exact source messages only; serialize role/content including tool messages. No source labels/actions/expected outputs enter the input.',
   interpretation_limit='Role markers consume the same 256-token budget and change which content is retained; the experiment combines speaker markers with changed truncation/retention, not a pure role-semantics intervention.',
   precision='Keep original c9ed88 runner and BF16-autocast environment, native_bf16=False. Explicit FP32 and BF16 development exports follow training.',
   evaluation='Development only, one selected seed; no test access, independent confirmation or robust architecture superiority claim.',
   human_review='pending',fresh_holdout='pending')


def notebook():
 def markdown(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
 def code(text):return dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[])
 cells=[markdown('''# One controlled BASE role-format experiment
This new sidecar changes **only explicit speaker tags** relative to the existing bilingual BASE seed42 run.
Keep the original1,000-update schedule, 256-token head+tail policy and working BF16-autocast environment. This stage was selected after development seed replication.
Original `context_roles_s42` targets a different BOTH dataset and remains deferred. No original file is replaced, no installation or test evaluation is performed.
Role markers consume tokens inside the same256-token cap, so they can also change retained content. This is a format experiment, not a pure role-semantics intervention.
'''),code('''import pathlib,json,hashlib,sys
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open from the ORIGINAL Windows round-three bundle root'
checks=json.loads((ROOT/'round3_role_context_tools_checksums.json').read_text())
for name,digest in checks.items():
    if name.endswith('.ipynb'):
        continue
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
from round3_role_context import verify_stage,run_context,export_development,summarize,export_results
plan,helper,counts=verify_stage(ROOT)
print('Python:',sys.executable)
print('Verified exact message boundaries:',counts)
print('Only change:',plan['only_changed_training_setting'])
print('Recorded native BF16 support:',plan['environment']['native_bf16'])
'''),markdown('''## Train the single new context run
This starts one frozen-runner child. The completed BASE maximum-input configuration already fits the GPU, so no duplicate multi-GB smoke model is saved.
Leave RESUME_CONTEXT False for a new run. Completed runs are verified/skipped. Existing interrupted folders are preserved and require the explicit resume switch after console.log inspection.
'''),code('''RESUME_CONTEXT=False
run_context(ROOT,resume=RESUME_CONTEXT)
'''),markdown('''## Development-only numerical exports
The selected context checkpoint is evaluated in one fresh child under FP32 and explicit BF16. Its saved input format is role_tags; exact source messages are used.
BF16 aggregate metrics must reproduce the selected Trainer log. Any mismatch is retained for inspection; do not retrain or rewrite labels to force agreement.
'''),code('''export_development(ROOT)
'''),code('''report=summarize(ROOT)
print(json.dumps(report,indent=2))
archive=export_results(ROOT)
print('Return:',archive.resolve())
print('One development-selected seed does not establish general architecture superiority.')
''')]
 for i,cell in enumerate(cells):cell['id']='role-context-'+str(i)
 return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python3 (existing CUDA kernel)','language':'python','name':'python3'}},cells=cells)


def prepare(out,bundle,replication_return,seed_tools):
 out=pathlib.Path(out);archive=out.with_suffix('.zip')
 if out.exists() or archive.exists():raise ValueError('Choose a fresh role-context tools output destination')
 plan=context_plan(bundle,replication_return,seed_tools);out.mkdir(parents=True)
 shutil.copy2(ROOT/'scripts/round3_role_context.py',out/'round3_role_context.py')
 (out/PLAN_NAME).write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'19_round3_role_context.ipynb').write_text(json.dumps(notebook(),ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'ROUND3_ROLE_CONTEXT_START.txt').write_text('''ROUND3 — SINGLE CONTROLLED ROLE-CONTEXT EXPERIMENT
1. Extract these FIVE unique new files into the ORIGINAL existing Windows bundle root.
   Keep original plan.json/checksums.json/c9 training runner/datasets unchanged.
   Existing notebook18 seed-stage helper, sidecar and tools-checksum files must remain.
2. Open19_round3_role_context.ipynb and keep the EXISTING working CUDA kernel.
   Verification checks the completed three-seed round3_replication_summary.json,
   passed round3_precision_audit/comparison.json, original BASE seed42 metadata/weights,
   pinned sources, datasets and package/precision environment. No new installation.
3. This new run is context_roles_base_s42: bilingual BASE, seed42, batch1/accumulation32,
   Adafactor, maximum256 head+tail,1,000updates/warmup100/dev-evaluation250.
   ONLY input_format changes from contents to role_tags. Source messages preserve
   real role/content boundaries, including tool messages. Annotation fields are excluded.
   Role markers also consume the fixed256-token budget and can change retained content;
   interpret the result as the combined formatting/retention change, not pure semantics.
4. The old original-plan context_roles_s42 uses the BOTH dataset and stays deferred.
   It is not renamed or substituted. The parent plan/checksums are never changed.
5. Run the one training cell. No duplicate full-model smoke checkpoint is needed:
   maximum model/input shapes already fit in audited completed BASE seed42 training.
   Existing completed context runs are verified/skipped. For interruption, inspect its
   console.log and set RESUME_CONTEXT=True. Empty/failed folders are preserved.
6. Run development export: one fresh child loads the selected model and exports
   explicit FP32 and BF16 scores, using its saved role_tags input policy. Only
   dev English/dev silver are read. BF16 aggregate values must match the Trainer log.
   Mismatches are preserved and stop interpretation; no labels/settings are rewritten.
7. Native BF16 remains FALSE on the recorded GTX1650Ti. Preserve the same BF16-autocast
   behavior for comparability; no silent FP16 substitution/native-speed claim.
8. Return round3_role_context_results.zip: logs/resources/devscores/metadata and baseline
   references only. No model weights, raw train/test data or prompt text are included.
   One seed on a reused development set is exploratory; human review/fresh evaluation
   remain pending. Additional seeds would be a separately frozen later decision.

A1,000-update job previously required roughly1.5–3hours on this machine; runtime can
vary. Keep power connected and do not start another GPU process concurrently.
''',encoding='utf-8')
 checks={path.name:sha(path) for path in out.iterdir() if path.is_file()}
 (out/TOOLS_CHECKS).write_text(json.dumps(checks,indent=2),encoding='utf-8')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as result:
  for path in sorted(out.iterdir()):result.write(path,path.name)
 print('Prepared additive role-context tools:',archive);return archive


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=pathlib.Path,default=ROOT/'data/round3_role_context_tools')
 parser.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle')
 parser.add_argument('--replication-return',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle/round3_replication_results')
 parser.add_argument('--seed-tools',type=pathlib.Path,default=ROOT/'data/round3_replication_tools')
 args=parser.parse_args();prepare(args.out,args.bundle,args.replication_return,args.seed_tools)


if __name__=='__main__':main()
