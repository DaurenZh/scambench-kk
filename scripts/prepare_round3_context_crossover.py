"""Build an additive inference-only development context crossover notebook."""
import argparse
import json
import pathlib
import shutil
import zipfile

from round3_context_crossover import PLAN_NAME, TOOLS_CHECKS, HELPER_SHA, load, sha

ROOT = pathlib.Path(__file__).resolve().parents[1]


def crossover_plan(bundle, long_return, seed_tools, long_tools):
    bundle, long_return, seed_tools, long_tools = map(pathlib.Path, [bundle, long_return, seed_tools, long_tools])
    seed = load(seed_tools / 'ROUND3_REPLICATION_PLAN.json')
    if sha(seed_tools / 'replicate_round3.py') != HELPER_SHA:
        raise ValueError('Keep the delivered notebook18 helper')
    if sha(bundle / 'plan.json') != seed['parent_plan_sha256']:
        raise ValueError('Original parent differs')
    for name, digest in seed['frozen_sources'].items():
        if sha(bundle / name) != digest:
            raise ValueError('Original frozen source differs: ' + name)
    long_plan = load(long_tools / 'ROUND3_LONG_CONTEXT_PLAN.json')
    if (long_return / 'ROUND3_LONG_CONTEXT_PLAN.json').read_bytes() != (long_tools / 'ROUND3_LONG_CONTEXT_PLAN.json').read_bytes():
        raise ValueError('Returned long-context sidecar differs')
    returned_summary = load(long_return / 'summary.json')
    if (returned_summary.get('status') != 'BF16_AGGREGATES_MATCH_LOGS'
            or returned_summary.get('sidecar_sha256') != sha(long_tools / 'ROUND3_LONG_CONTEXT_PLAN.json')):
        raise ValueError('Passed native long-context exports are required')
    audit_path = bundle / seed['precision_audit']['relative_path']
    audit = load(audit_path)
    if sha(audit_path) != seed['precision_audit']['sha256'] or audit.get('status') != 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS':
        raise ValueError('Passed original precision audit differs')
    baseline = next(item for item in load(bundle / 'plan.json')['runs'] if item['id'] == 'data_base_s42')
    sources = {
        'plan.json': sha(bundle / 'plan.json'), 'checksums.json': sha(bundle / 'checksums.json'),
        **seed['frozen_sources'],
        **{name: sha(seed_tools / name) for name in ['replicate_round3.py', 'ROUND3_REPLICATION_PLAN.json', 'round3_replication_tools_checksums.json']},
        **{name: sha(long_tools / name) for name in ['round3_long_context.py', 'ROUND3_LONG_CONTEXT_PLAN.json', 'round3_long_context_tools_checksums.json']},
    }
    ledger = load(bundle / 'checksums.json')
    development = {name: ledger[name] for name in ['datasets/base/manifest.json', 'datasets/base/dev_en.jsonl', 'datasets/base/dev_silver.jsonl']}
    for name, digest in development.items():
        if sha(bundle / name) != digest:
            raise ValueError('Canonical development bytes differ')
    base_reference = audit['runs']['data_base_s42']
    long_metadata = load(long_return / 'context_long512_base_s42/EXPORT_MANIFEST.json')
    if (long_metadata.get('status') != 'BF16_AGGREGATES_MATCH_LOGS'
            or long_metadata.get('sidecar_sha256') != sha(long_tools / 'ROUND3_LONG_CONTEXT_PLAN.json')
            or long_metadata.get('executed_stage_helper_sha256') != sha(long_tools / 'round3_long_context.py')):
        raise ValueError('Verified long-context execution provenance is required')
    models = {}
    for model_id, spec, reference, source_root, native_relative in [
        ('base256', baseline, base_reference, bundle / 'round3_precision_audit/data_base_s42', 'round3_precision_audit/data_base_s42'),
        ('long512', dict(baseline, id='context_long512_base_s42', group='context', max_length=512),
         long_metadata, long_return / 'context_long512_base_s42', 'round3_results/context_long512_base_s42/long_dev_exports'),
    ]:
        exports = {}
        for precision in ['fp32', 'bf16']:
            name = 'dev_scores_' + precision + '.json'
            path = source_root / name
            if sha(path) != reference['output_sha256'][name]:
                raise ValueError('Native development export fingerprint differs')
            exports[precision] = dict(relative_path=native_relative + '/' + name, sha256=sha(path))
        models[model_id] = dict(spec=spec, source_sha256=reference['source_sha256'],
                               model_weights_sha256=reference['model_weights_sha256'],
                               best_model_checkpoint=load(source_root / 'dev_scores_fp32.json')['best_model_checkpoint'],
                               native_exports=exports,
                               native_metrics={precision: reference[precision + '_metrics'] for precision in ['fp32', 'bf16']})
    return dict(schema='round3-context-crossover-v1', source_sha256=sources, development_sha256=development,
                environment=seed['environment'], models=models,
                completed_references={
                    'precision_audit': dict(relative_path=seed['precision_audit']['relative_path'], sha256=sha(audit_path)),
                    'long_context_summary': dict(relative_path='round3_long_context_summary.json', sha256=sha(long_return / 'summary.json')),
                },
                cells='Two saved training caps256/512 crossed with applied evaluation caps256/512, each under FP32 and BF16. No parameter updates.',
                native_gate='Both native models and both numerical paths must reproduce all18 metrics and every saved native class prediction before any changed-cap inference.',
                original_files='No original model, run.json, source, dataset or prior export is edited. Only a copied inference run max_length is overridden.',
                input='Contents-only head+tail and batch-one frozen inference; no speaker tags, windows, thresholds or calibration.',
                selection_scope='Prepared after repeatedly selected development comparisons; descriptive sensitivity analysis, not fresh confirmation or causal architecture attribution.',
                interpretation='Within-checkpoint evaluation-cap contrasts change retained tokens and positions. Across-checkpoint contrasts also include the fitted optimization trajectories and checkpoint selection. No winning setting is promoted.',
                resources='Only one model resides on GPU at a time. This is inference-only, not a warmed latency benchmark. Actual runtime remains unmeasured.',
                human_review='pending', fresh_holdout='pending')


def notebook():
    def markdown(text):
        return dict(cell_type='markdown', metadata={}, source=text.splitlines(keepends=True))
    def code(text):
        return dict(cell_type='code', metadata={}, source=text.splitlines(keepends=True), execution_count=None, outputs=[])
    cells = [markdown('''# Context crossover — saved models, inference only
Evaluate the saved 256-token and 512-token checkpoints at both input caps. This requires **no training, installation or parameter updates**.
Keep contents-only head+tail, batch-one inference and separate FP32/BF16 paths. Original run files and weights are never changed.
The existing development set selected these models and this follow-up. Results are descriptive sensitivity analysis, not independent confirmation or a new deployable winner.
'''), code('''import pathlib,json,hashlib,sys
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open from the ORIGINAL Windows round3 bundle root'
checks=json.loads((ROOT/'round3_context_crossover_tools_checksums.json').read_text())
for name,digest in checks.items():
    if name.endswith('.ipynb'):
        continue
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
from round3_context_crossover import verify_stage,run_inference,export_results
plan,helper,rows,records=verify_stage(ROOT)
print('Kernel:',sys.executable)
print('Development rows:',{name:len(values) for name,values in rows.items()})
print('Parameter updates: 0. Native BF16 acceleration is not claimed.')
'''), markdown('''## Verify native predictions, then cross the input caps
A single fresh child loads one checkpoint at a time. Both native models must reproduce all 18 development metrics and every class prediction under both numerical modes before any changed-cap comparison.
Raw logit differences are recorded diagnostically; bitwise logits are not required. A mismatch is retained and skips the changed-cap cells.
The helper reads canonical development data and saved model metadata; it never opens training/test corpora or optimizer checkpoints.
'''), code('''report=run_inference(ROOT)
print('Status:',report['status'])
if report['status']=='COMPLETED_NATIVE_REFERENCES_REPRODUCED':
    for name,cell in report['cells'].items():
        print(name,'trained cap',cell['training_max_length'],'applied cap',cell['evaluation_max_length'],
              'macro-F1',round(cell['metrics']['macro_f1'],6),'silver-KK',round(cell['metrics']['kk_macro_f1'],6))
else:
    print('Comparison stopped. Retain the mismatch/partial evidence and package it below.')
'''), markdown('''## Return compact development evidence
The ZIP contains scores, metrics, reproduction status, source metadata and logs, without model weights or raw conversation text. A native mismatch is a diagnostic result, not permission to retrain or change settings.
'''), code('''archive=export_results(ROOT)
print('Return:',archive.resolve())
print('No historical test evaluation, threshold selection or Model B/UI promotion occurred.')
''')]
    for index, cell in enumerate(cells):
        cell['id'] = 'context-crossover-' + str(index)
    return dict(nbformat=4, nbformat_minor=5,
                metadata={'kernelspec': {'display_name': 'Python3 (existing CUDA kernel)', 'language': 'python', 'name': 'python3'}},
                cells=cells)


def prepare(out, bundle, long_return, seed_tools, long_tools):
    out = pathlib.Path(out)
    archive = out.with_suffix('.zip')
    if out.exists() or archive.exists():
        raise ValueError('Choose a fresh crossover tools destination')
    plan = crossover_plan(bundle, long_return, seed_tools, long_tools)
    out.mkdir(parents=True)
    shutil.copy2(ROOT / 'scripts/round3_context_crossover.py', out / 'round3_context_crossover.py')
    (out / PLAN_NAME).write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    (out / '21_round3_context_crossover.ipynb').write_text(json.dumps(notebook(), ensure_ascii=False, indent=2), encoding='utf-8')
    (out / 'ROUND3_CONTEXT_CROSSOVER_START.txt').write_text('''ROUND3 — INFERENCE-ONLY CONTEXT CROSSOVER
1. Extract these FIVE unique files into the ORIGINAL existing Windows bundle root.
   Keep saved BASE256 and LONG512 models, notebook18 helper/sidecar files, notebook20
   files/summary and existing native development exports. Compact result ZIPs contain
   no weights and cannot run this analysis by themselves.
2. Open21_round3_context_crossover.ipynb with the EXISTING working CUDA kernel.
   No installation, training, gradients, optimizer or checkpoint continuation.
3. Run preflight, inference, then package cells. One fresh child loads one model at
   a time. It first reproduces BOTH native input caps under FP32 and BF16, checking
   all18 metrics and every saved native class prediction. Any mismatch is retained
   and stops all changed-cap comparisons. Raw logit deltas are diagnostic only.
4. After both native gates pass, evaluate the256-trained model at512 and the512-
   trained model at256, keeping contents/head+tail and all other inference settings.
   Every score records training_max_length separately from evaluation_max_length.
   Original run.json, model weights and prior exports remain unchanged.
5. Return round3_context_crossover_results.zip. It includes development scores,
   metrics, native checks, source metadata and logs; no weights or raw text.
   Existing output folders/ZIPs are preserved. If interrupted or failed, inspect
   and package the retained evidence; do not rerun into an incomplete folder.
6. This is a post-development-selected, single-seed sensitivity analysis. It does
   not prove a causal architecture effect or select a deployable winner, test
   threshold or Model B/UI replacement. Human review/fresh evaluation are pending.
   Native BF16 support remains false; no native-acceleration claim is made.
''', encoding='utf-8')
    checks = {path.name: sha(path) for path in sorted(out.iterdir())}
    (out / TOOLS_CHECKS).write_text(json.dumps(checks, indent=2), encoding='utf-8')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as result:
        for path in sorted(out.iterdir()):
            result.write(path, path.name)
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle')
    parser.add_argument('--long-return', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle/round3_long_context_results')
    parser.add_argument('--seed-tools', type=pathlib.Path, default=ROOT / 'data/round3_replication_tools')
    parser.add_argument('--long-tools', type=pathlib.Path, default=ROOT / 'data/round3_long_context_tools')
    parser.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/round3_context_crossover_tools')
    args = parser.parse_args()
    archive = prepare(args.out, args.bundle, args.long_return, args.seed_tools, args.long_tools)
    print(archive, 'SHA256', sha(archive))


if __name__ == '__main__':
    main()
