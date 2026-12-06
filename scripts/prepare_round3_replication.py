"""Prepare additive seed-replication tools after the passed precision audit."""
import argparse
import copy
import hashlib
import json
import pathlib
import shutil
import zipfile

from replicate_round3 import (PLAN_NAME,TOOLS_CHECKS,FROZEN_PLAN_SHA,FROZEN_CHECKSUMS_SHA,
                              FROZEN_SOURCES,RUN_IDS,PARTS,sha,load)
ROOT=pathlib.Path(__file__).resolve().parents[1]


def replication_plan(bundle,audit_path,seed42_source):
 bundle=pathlib.Path(bundle);audit_path=pathlib.Path(audit_path);seed42_source=pathlib.Path(seed42_source)
 if sha(bundle/'plan.json')!=FROZEN_PLAN_SHA or sha(bundle/'checksums.json')!=FROZEN_CHECKSUMS_SHA:
  raise ValueError('Original frozen plan or checksum ledger differs')
 for name,digest in FROZEN_SOURCES.items():
  if sha(bundle/name)!=digest:raise ValueError('Frozen source changed: '+name)
 parent=load(bundle/'plan.json');specs={r['id']:r for r in parent['runs']};audit=load(audit_path)
 if audit.get('status')!='COMPLETED_BF16_AGGREGATES_MATCH_LOGS' or audit.get('plan_sha256')!=FROZEN_PLAN_SHA:
  raise ValueError('Passed matching-precision audit required before freezing the seed stage')
 if set(audit.get('runs',{}))!={'data_base_s42','data_en_plus_s42','data_kk_plus_s42','data_both_s42'}:
  raise ValueError('Expected the completed four-way precision audit')
 if any(not record['bf16_vs_logged']['all_metrics_match_logged'] or not record['bf16_vs_logged']['all_aggregate_error_counts_match_logged'] for record in audit['runs'].values()):
  raise ValueError('Resolve the precision reproduction mismatch before another training stage')
 checks=load(bundle/'checksums.json');datasets={};seed42={};runs=[]
 for dataset in ['base','en_plus']:
  for name in ['manifest.json',*[part+'.jsonl' for part in PARTS]]:
   relative='datasets/'+dataset+'/'+name;digest=sha(bundle/relative)
   if checks.get(relative)!=digest:raise ValueError('Original dataset differs: '+relative)
   datasets[relative]=digest
  run_id='data_'+dataset+'_s42';record=audit['runs'][run_id]
  for filename,digest in record['source_sha256'].items():
   path=seed42_source/run_id/filename
   # Returned compact records omit config/weights; the passed audit retains
   # their Windows fingerprints for mandatory verification on that machine.
   if path.is_file() and sha(path)!=digest:raise ValueError('Returned seed42 record differs from passed audit: '+filename)
  seed42[dataset]=dict(id=run_id,model_weights_sha256=record['model_weights_sha256'],source_sha256=record['source_sha256'],
     logged_bf16_macro_f1=record['logged_development_metrics']['macro_f1'],fp32_macro_f1=record['fp32_metrics']['macro_f1'])
 for run_id in RUN_IDS:
  dataset='base' if '_base_' in run_id else 'en_plus';seed=int(run_id[-1])
  if dataset=='base':
   run=copy.deepcopy(specs[run_id]);registered=True
  else:
   run=copy.deepcopy(specs['data_en_plus_s42']);run.update(id=run_id,group='replication',seed=seed);registered=False
  run['registered_in_parent_plan']=registered;runs.append(run)
 environment=copy.deepcopy(audit['environment'])
 if environment.get('native_bf16') is not False or environment.get('default_bf16_query') is not True:
  raise ValueError('Expected the recorded BF16-autocast environment with native BF16 unavailable')
 return dict(schema='round3-seed-replication-v1',stage='base-versus-english-addition-seeds0-and1',
   parent_plan_sha256=FROZEN_PLAN_SHA,parent_checksum_ledger_sha256=FROZEN_CHECKSUMS_SHA,frozen_sources=FROZEN_SOURCES,
   dataset_sha256=datasets,precision_audit=dict(relative_path='round3_precision_audit/comparison.json',sha256=sha(audit_path),
     audit_script_sha256=audit['audit_script_sha256'],required_status='COMPLETED_BF16_AGGREGATES_MATCH_LOGS'),
   seed42=seed42,runs=runs,environment=environment,expected_seeds=[42,0,1],
   smoke_policy='reuse_verified_completed_seed42_same_configuration',
   smoke_rationale='Only random seeds change. Audited completed seed42 full runs establish fit for identical model/data/input shapes. No redundant multi-GB smoke model copies are generated.',
   selection_timing='This stage was selected after the four-way development screen and passed precision audit. The seed0/1 protocol is frozen prospectively before its execution.',
   matrix_scope='All arms retain the bilingual base; en_plus adds651English examples. Original both-data seed runs remain registered in the parent plan but are not selected in this stage.',
   controls='Pinned pretrained model, original c9ed88 runner, 1000 updates, warmup100, dev evaluation250, batch1, accumulation32, Adafactor, unchanged reported BF16-autocast path.',
   precision='Native BF16 is false on the recorded GTX1650Ti. BF16 autocast is retained for comparability; no FP16 substitution or native-speed claim.',
   reporting='Retain all seeds. Separately summarize Trainer BF16 checkpoint-selection and FP32 inference metrics; report incomplete n<3 and sample SD, not confidence intervals.',
   human_review='pending',fresh_holdout='pending',test_access='No test-partition reads or inference in this seed stage.',
   runtime_estimate='Four runs total roughly6–12hours based on measured~88–180minutes/run, plus development exports. Estimate only; pause between runs/pairs.')


def notebook():
 def markdown(text):return dict(cell_type='markdown',metadata={},source=text.splitlines(keepends=True))
 def code(text):return dict(cell_type='code',metadata={},source=text.splitlines(keepends=True),execution_count=None,outputs=[])
 cells=[markdown('''# Round 3: prospectively frozen seed replication
Compare the **bilingual base** with **base +651 English additions**, using seeds0 and1 in addition to existing seed42.
This stage was selected after the four-way development screen and passed BF16 precision audit. The seed0/1 protocol is now frozen before execution.
Keep the existing Windows CUDA kernel, original data, sources and precision. No installation or test-evaluation step is included.
The four runs may require roughly6–12hours plus inference exports. Each run has its own cell so you can pause. This is an estimate, not a guarantee.
'''),code('''import pathlib,json,hashlib,sys
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open this notebook in the ORIGINAL Windows round-three bundle'
checks=json.loads((ROOT/'round3_replication_tools_checksums.json').read_text())
for name,digest in checks.items():
    if name.endswith('.ipynb'):
        continue  # Saving notebook outputs changes its bytes.
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
from replicate_round3 import verify_stage,launch_training,export_development,summarize,export_results
plan,audit=verify_stage(ROOT)
print('Python:',sys.executable)
print('Audited precision:',plan['environment']['default_bf16_query'],'native BF16:',plan['environment']['native_bf16'])
print('No new smoke model copies: audited seed42 runs establish hardware fit for unchanged configurations.')
'''),markdown('''## Seed0 pair
Each call starts exactly one frozen training child. Existing completed runs are verified and skipped. An interrupted full run requires its own resume switch after inspecting console.log. Empty/failed folders are preserved.
The completed model is then evaluated on development inputs under explicit FP32 and BF16; weights and test data stay on Windows.
''')]
 for run_id,label in [('replicate_base_s0','BASE_S0'),('replicate_en_plus_s0','EN_PLUS_S0')]:
  cells.append(code(f'''RESUME_{label}=False
launch_training(ROOT,'{run_id}',resume=RESUME_{label})
export_development(ROOT,'{run_id}')
'''))
 cells.append(markdown('''## Pause here if needed, then seed1 pair
The checkpoint schedule and completed outputs are preserved. Close no active child process except through notebook interruption; resume the affected run using its switch.
Do not choose a winning seed or drop unfavorable runs.
'''))
 for run_id,label in [('replicate_base_s1','BASE_S1'),('replicate_en_plus_s1','EN_PLUS_S1')]:
  cells.append(code(f'''RESUME_{label}=False
launch_training(ROOT,'{run_id}',resume=RESUME_{label})
export_development(ROOT,'{run_id}')
'''))
 cells.append(code('''# Can run even if some seeds are unfinished. Missing seeds are explicit; n<3 is incomplete.
report=summarize(ROOT)
print(json.dumps(report['groups'],indent=2))
archive=export_results(ROOT)
print('Return:',archive.resolve())
'''))
 for i,cell in enumerate(cells):cell['id']='seed-replication-'+str(i)
 return dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python3 (existing CUDA kernel)','language':'python','name':'python3'}},cells=cells)


def prepare(out,bundle,audit_path,seed42_source):
 out=pathlib.Path(out);archive=out.with_suffix('.zip')
 if out.exists() or archive.exists():raise ValueError('Choose a fresh additive-tools output destination')
 plan=replication_plan(bundle,audit_path,seed42_source);out.mkdir(parents=True)
 shutil.copy2(ROOT/'scripts/replicate_round3.py',out/'replicate_round3.py')
 (out/PLAN_NAME).write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'18_round3_seed_replication.ipynb').write_text(json.dumps(notebook(),ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'ROUND3_REPLICATION_START.txt').write_text('''ROUND3 — ADDITIVE SEED REPLICATION AFTER THE PASSED PRECISION AUDIT
1. Extract these FIVE new files into the ORIGINAL existing Windows round-three folder.
   Do not replace plan.json/checksums.json/train_transformer.py/run_round3.py/datasets.
2. Keep the original working CUDA environment. Open 18_round3_seed_replication.ipynb.
   Verification requires the passed round3_precision_audit/comparison.json, completed
   original data_base_s42/data_en_plus_s42 metadata and weights, and unchanged datasets.
3. The sidecar records a NEW stage selected after the four-way development screen.
   Both candidates keep the bilingual base pool; en_plus adds651English examples.
   Original base seed0/1 IDs are reused; new English-addition IDs are explicitly
   registered in the sidecar. Original both-data seed jobs remain in the old plan
   but are not launched by this notebook. The old wrapper is not modified.
4. Run base seed0, then English-additions seed0. Pause after the pair if needed.
   Then run the two seed1 cells. Only random seeds differ from the audited seed42
   configurations, so completed source runs serve as verified hardware preflight;
   redundant multi-GB smoke checkpoints are not created or deleted.
5. Leave each RESUME switch False for a fresh run. Completed runs are verified/skipped.
   An interrupted run requires that run's switch=True after inspecting console.log.
   Existing empty/failed folders are preserved for inspection. Do not restart or
   change a completed run's update budget. Original c9ed88 runner retains recovery
   checkpoints at its recorded intervals. Keep original weights and checkpoint files.
6. Each completed run exports development-only logits under FP32 and explicit BF16
   autocast, keeping saved weights FP32. Matching existing exports are reused.
   BF16 aggregate metrics must reproduce its Trainer log; mismatches are preserved
   and stop progress for inspection. No new test evaluation or label tuning occurs.
7. BF16 native hardware support remains FALSE on the recorded GTX1650Ti; this stage
   preserves the original BF16-autocast behavior for comparability. It does not claim
   native BF16 acceleration and never silently switches to FP16 or installs packages.
8. Run the final cell to return round3_replication_results.zip: new run logs/resources,
   dev metrics/FP32+BF16 scores, parent/sidecar plans and seed42 audit references.
   No weights, raw conversation text or test artifacts are included.
9. Means and SAMPLE SD use all seeds42/0/1 separately for BF16 checkpoint selection
   and FP32 inference. Missing seeds/n<3 remain explicit. No best-seed selection or
   independent holdout claim is made. Human review and fresh evaluation remain pending.

TIME/DISK: Four runs total roughly6–12hours, based on measured~88–180minutes/run,
plus development exports; actual runtime can differ. Pause between independent runs.
Free disk is printed; checkpoints and final models require several GB per run.
No automatic cleanup, weight deletion or new dependency installation is performed.
''',encoding='utf-8')
 checks={p.name:sha(p) for p in out.iterdir() if p.is_file()}
 (out/TOOLS_CHECKS).write_text(json.dumps(checks,indent=2),encoding='utf-8')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as result:
  for path in sorted(out.iterdir()):result.write(path,path.name)
 print('Prepared additive seed tools:',archive)
 return archive


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=pathlib.Path,default=ROOT/'data/round3_replication_tools')
 parser.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle')
 parser.add_argument('--audit',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle/round3_precision_audit/comparison.json')
 parser.add_argument('--seed42-source',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle/round3_results (2)')
 args=parser.parse_args();prepare(args.out,args.bundle,args.audit,args.seed42_source)


if __name__=='__main__':main()
