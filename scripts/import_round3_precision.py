"""Verify and archive a development-only Round 3 precision-audit return on CPU.

No model loading, CUDA execution, test access or training. Returned raw JSON is
archived byte-for-byte. Trainer aggregate reproduction is distinguished from
unavailable original Trainer per-item predictions.
"""
import argparse
import csv
import json
import math
import pathlib
import re

import numpy as np
import audit_round3_precision as audit
from train_transformer import development_metrics
from summarize_deadline_results import paired_family_bootstrap

ROOT = pathlib.Path(__file__).resolve().parents[1]
AUDIT_SCRIPT_SHA = '5e6b7079b211246b64e12973e363cb8ac7ef336d5e2ad7b8826978a7ed92556e'
SOURCE_RECORDS = ('run.json', 'training_summary.json', 'training_resources.json', 'validation_metrics.json', 'training_log.json')
LIMITS = [
    'All comparisons use development data already used for checkpoint selection; these are exploratory, not independent test confirmation.',
    'One fitted training seed per configuration. Family-bootstrap intervals exclude training-seed and annotation uncertainty and are not selection/multiplicity adjusted.',
    'Silver Kazakh references inherit source labels; independent semantic and label review remains incomplete.',
    'BF16 rerun aggregates match recorded Trainer values. Original Trainer per-item predictions are unavailable, so their per-item identity is not established.',
    'Model weights, saved model configuration and checkpoint trainer-state files remain on Windows; their returned fingerprints are recorded, not independently replayed locally.',
    'The importer verifies extracted JSON files only. No returned result ZIP was supplied or verified.',
    'Reported BF16 autocast does not establish native BF16 hardware acceleration. FP32 reuse preserves the prior exported values.',
]


def expected_files():
    return {'comparison.json'} | {run + '/' + name for run in audit.RUNS for name in ['comparison.json', 'dev_scores_fp32.json', 'dev_scores_bf16.json']}


def collect_returned(source):
    """Inventory before reading: reject arbitrary model/test files and symlinks."""
    source = pathlib.Path(source).resolve()
    if not source.is_dir():
        raise ValueError('Supply the extracted audit directory, not a ZIP or model folder')
    found = {}
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink not allowed in returned audit')
        if not path.is_file() or path.name == '.DS_Store':
            continue
        name = path.relative_to(source).as_posix()
        if name not in expected_files():
            raise ValueError('Unexpected audit file; development-only JSON required: ' + name)
        if path.stat().st_size > 2_000_000:
            raise ValueError('Unexpectedly large audit JSON')
        found[name] = path
    if set(found) != expected_files():
        raise ValueError('Expected the master comparison plus three JSON files per run')
    return {name: path.read_bytes() for name, path in found.items()}


def parse(data):
    return json.loads(data.decode('utf-8-sig'))


def sha_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


def require_hash(value, name):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('Invalid SHA-256 metadata: ' + name)


def strict_score_rows(export):
    if set(export.get('partitions', {})) != set(audit.DEV_NAMES) or export.get('partition_selection') != 'dev_only':
        raise ValueError('Only the two development partitions are allowed')
    if export.get('classes') != audit.CLASSES:
        raise ValueError('Unexpected class order')
    for name in ['manifest_sha256', 'model_weights_sha256']:
        require_hash(export.get(name), name)
    for part, rows in export['partitions'].items():
        if not isinstance(rows, list) or not rows:
            raise ValueError('Empty or malformed development score list')
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Malformed development score row')
            if any(not isinstance(row.get(k), str) or not row[k].strip() for k in ['id', 'family']):
                raise ValueError('IDs and families must be nonempty strings')
            if type(row.get('label')) is not int or row['label'] not in [0, 1, 2]:
                raise ValueError('Labels must be integer class indices')
            values = row.get('logits')
            if not isinstance(values, list) or len(values) != 3 or any(type(v) not in [int, float] or not math.isfinite(v) for v in values):
                raise ValueError('Logits must contain three finite numeric values')


def assert_equal(actual, claimed, context):
    """Tolerant floats, strict booleans and structure for returned numeric claims."""
    if isinstance(actual, dict):
        if not isinstance(claimed, dict) or set(actual) != set(claimed):
            raise ValueError('Returned claim structure differs: ' + context)
        for key in actual:
            assert_equal(actual[key], claimed[key], context + '/' + key)
    elif isinstance(actual, list):
        if not isinstance(claimed, list) or len(actual) != len(claimed):
            raise ValueError('Returned claim list differs: ' + context)
        for i, value in enumerate(actual):
            assert_equal(value, claimed[i], context + '/' + str(i))
    elif isinstance(actual, bool):
        if type(claimed) is not bool or actual is not claimed:
            raise ValueError('Returned boolean differs: ' + context)
    elif isinstance(actual, (float, int)):
        if type(claimed) not in [float, int] or not math.isfinite(claimed) or not math.isclose(float(actual), float(claimed), rel_tol=0., abs_tol=1e-10):
            raise ValueError('Returned metric/count differs: ' + context)
    elif actual != claimed:
        raise ValueError('Returned claim differs: ' + context)


def verify_precision_metadata(fp32, bf16, comparison, environment, prior_sha):
    provenance = fp32.get('precision_provenance', {})
    if provenance.get('weights_dtype') != 'float32' or provenance.get('origin') != 'reused unchanged valid existing dev_scores.json' or provenance.get('source_sha256') != prior_sha:
        raise ValueError('Prior FP32 provenance differs')
    if provenance.get('forward') != 'Existing exporter without autocast; inferred FP32 from frozen source, not a prior recorded dtype field.':
        raise ValueError('FP32 forward-precision provenance differs')
    provenance = bf16.get('precision_provenance', {})
    expected = dict(weights_dtype='float32', forward='torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)',
                    evaluation_mode=True, gradient_mode='inference_mode in frozen infer_logits', batch_size=1, padding_multiple=8, logit_export_dtype='float32 after forward')
    for key, value in expected.items():
        if type(value) is bool:
            if provenance.get(key) is not value:
                raise ValueError('BF16 precision metadata differs: ' + key)
        elif provenance.get(key) != value:
            raise ValueError('BF16 precision metadata differs: ' + key)
    if type(provenance.get('native_bf16')) is not bool or provenance['native_bf16'] is not environment.get('native_bf16'):
        raise ValueError('BF16 native capability flag differs')
    if comparison.get('recorded_training_precision') != 'bf16':
        raise ValueError('Expected reported BF16 training')


def family_intervals(aligned, rows, rounds=2000):
    """Preserve English/Kazakh family dependence; delta is EN-addition minus base."""
    base = aligned['data_base_s42']; extra = aligned['data_en_plus_s42']; result = {}
    for scope, parts in [('pooled', audit.DEV_NAMES), ('en', ('dev_en',)), ('silver_kk', ('dev_silver',))]:
        combined = []
        for part in parts:
            a = np.asarray(base[part]).argmax(1); b = np.asarray(extra[part]).argmax(1)
            combined += [dict(family=r['family'], label=r['label'], mlp=int(x), diffusion=int(y)) for r, x, y in zip(rows[part], a, b)]
        for binary in [False, True]:
            values = [dict(r, label=int(r['label'] != 0), mlp=int(r['mlp'] != 0), diffusion=int(r['diffusion'] != 0)) for r in combined] if binary else combined
            interval = paired_family_bootstrap(values, 2 if binary else 3, rounds=rounds)
            from sklearn.metrics import f1_score
            labels = [r['label'] for r in values]
            delta = f1_score(labels, [r['diffusion'] for r in values], labels=list(range(2 if binary else 3)), average='macro', zero_division=0) - f1_score(labels, [r['mlp'] for r in values], labels=list(range(2 if binary else 3)), average='macro', zero_division=0)
            interval.update(contrast='English-addition run minus base run', seed=42, point_delta=float(delta), precision='BF16 autocast',
                            scope='Conditional development comparison of one fitted seed; not selection-adjusted, multiplicity-adjusted or independent confirmation')
            result[scope + '/' + ('binary' if binary else 'three_class')] = interval
    return result


def verify_returned(source, bundle, originals, rounds=2000):
    files = collect_returned(source); master = parse(files['comparison.json'])
    if master.get('schema') != 'round3-precision-audit-v1' or set(master.get('runs', {})) != set(audit.RUNS):
        raise ValueError('Incomplete or unknown precision audit schema/runs')
    plan, datasets, fingerprints = audit.verify_sources(bundle)
    if master.get('plan_sha256') != audit.FROZEN_PLAN_SHA or master.get('source_sha256') != fingerprints or master.get('audit_script_sha256') != AUDIT_SCRIPT_SHA:
        raise ValueError('Returned audit source fingerprints differ from pinned source')
    environment = master.get('environment', {})
    if environment.get('cuda_available') is not True or environment.get('gpu') != 'NVIDIA GeForce GTX 1650 Ti' or environment.get('compute_capability') != [7, 5]:
        raise ValueError('Unexpected reported CUDA environment')
    if environment.get('default_bf16_query') is not True or environment.get('native_bf16') is not False or environment.get('native_bf16_query') != 'including_emulation=False':
        raise ValueError('Reported native/emulated BF16 capability differs')
    planned = {r['id']: r for r in plan['runs']}; reports = {}; raw_hashes = {}; aligned_bf16 = {}; differences = []; metric_rows = []
    for runid, dataset in audit.RUNS.items():
        comp = parse(files[runid + '/comparison.json'])
        assert_equal(comp, master['runs'][runid], runid + '/master-run-copy')
        folder = pathlib.Path(originals) / runid
        run, summary, logged, resource = audit.verify_run_metadata(folder, planned[runid], fingerprints['datasets/' + dataset + '/manifest.json'])
        if comp.get('dataset') != dataset or set(comp.get('source_sha256', {})) != set(SOURCE_RECORDS) | {'config.json'}:
            raise ValueError('Unexpected returned source inventory')
        for name in SOURCE_RECORDS:
            path = folder / name; actual = audit.sha(path)
            if comp['source_sha256'][name] != actual:
                raise ValueError('Original run record changed: ' + runid + '/' + name)
            raw_hashes[runid + '/' + name] = actual
        require_hash(comp['source_sha256']['config.json'], 'unreturned config fingerprint')
        checkpoint = comp.get('checkpoint', {})
        if checkpoint.get('selected_checkpoint') != 'checkpoint-1000' or checkpoint.get('trainer_state_present') is not True:
            raise ValueError('Selected checkpoint metadata differs')
        require_hash(checkpoint.get('trainer_state_sha256'), 'unreturned trainer state')
        prior_path = folder / 'dev_scores.json'; prior = audit.load(prior_path); prior_sha = audit.sha(prior_path)
        raw_hashes[runid + '/dev_scores.json'] = prior_sha
        if comp.get('fp32_existing_source_sha256') != prior_sha:
            raise ValueError('Prior FP32 score file changed')
        require_hash(comp.get('model_weights_sha256'), 'unreturned model weights')
        if comp.get('current_packages_match_recorded') is not True or comp.get('recorded_packages') != run['packages']:
            raise ValueError('Reported package identity differs')
        for package, value in run['packages'].items():
            observed = environment.get('torch') if package == 'torch' else environment.get('packages', {}).get(package)
            if observed != value:
                raise ValueError('Audit package environment differs: ' + package)
        modes = {mode: parse(files[runid + '/dev_scores_' + mode + '.json']) for mode in ['fp32', 'bf16']}
        verify_precision_metadata(modes['fp32'], modes['bf16'], comp, environment, prior_sha)
        aligned = {}; computed = {}; comparisons = {}
        strict_score_rows(prior)
        for mode, export in modes.items():
            strict_score_rows(export)
            name = 'dev_scores_' + mode + '.json'
            if sha_bytes(files[runid + '/' + name]) != comp.get('output_sha256', {}).get(name):
                raise ValueError('Audit output score checksum mismatch')
            if export.get('window_aggregation') != 'mean logits per conversation':
                raise ValueError('Unexpected window aggregation')
            aligned[mode] = audit.align_scores(export, datasets[dataset], run, summary, comp['model_weights_sha256'])
            pooled = datasets[dataset]['dev_en'] + datasets[dataset]['dev_silver']
            computed[mode] = development_metrics(aligned[mode]['dev_en'] + aligned[mode]['dev_silver'], pooled, audit.CLASSES)
            assert_equal(computed[mode], comp[mode + '_metrics'], runid + '/' + mode + '/metrics')
            comparisons[mode] = audit.compare_metrics(computed[mode], logged, audit.DEV_COUNTS)
            assert_equal(comparisons[mode], comp[mode + '_vs_logged'], runid + '/' + mode + '/comparison')
            for scope, prefix in [('pooled', ''), ('en', 'en_'), ('silver_kk', 'kk_')]:
                metric_rows.append(dict(run=runid, precision=mode, scope=scope, **{m: computed[mode][prefix + m] for m in audit.METRIC_NAMES}))
        # Exact preservation includes all original rows, IDs, labels and logits.
        audit.align_scores(prior, datasets[dataset], run, summary, comp['model_weights_sha256'])
        if prior['partitions'] != modes['fp32']['partitions']:
            raise ValueError('Prior FP32 partitions/logits were changed')
        expected_logged = {key.removeprefix('eval_'): value for key, value in logged.items() if key.removeprefix('eval_') in computed['fp32']}
        assert_equal(expected_logged, comp.get('logged_development_metrics'), runid + '/logged-original-values')
        flips = audit.compare_predictions(aligned['fp32'], aligned['bf16'], datasets[dataset])
        assert_equal(flips, comp['bf16_vs_fp32_predictions'], runid + '/precision-flips')
        for part in audit.DEV_NAMES:
            fp = np.asarray(aligned['fp32'][part]); bf = np.asarray(aligned['bf16'][part]); p = fp.argmax(1); q = bf.argmax(1)
            for i in np.flatnonzero(p != q):
                row = datasets[dataset][part][int(i)]
                differences.append(dict(run=runid, partition=part, id=row['id'], family=row['family'], reference_label=row['label'],
                                        fp32_prediction=int(p[i]), bf16_prediction=int(q[i]), binary_changed=bool((p[i] == 0) != (q[i] == 0)),
                                        fp32_top_two_margin=float(np.sort(fp[i])[-1] - np.sort(fp[i])[-2]), bf16_top_two_margin=float(np.sort(bf[i])[-1] - np.sort(bf[i])[-2])))
        aligned_bf16[runid] = aligned['bf16']
        reports[runid] = dict(dataset=dataset, selected_checkpoint='checkpoint-1000', model_weights_sha256_reported=comp['model_weights_sha256'],
                             model_weights_locally_verified=False, metrics=computed, comparisons_with_logged=comparisons, precision_flips=flips,
                             original_fp32_partitions_exactly_preserved=True)
    complete = all(r['comparisons_with_logged']['bf16']['all_metrics_match_logged'] and r['comparisons_with_logged']['bf16']['all_aggregate_error_counts_match_logged'] for r in reports.values())
    expected_status = 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS' if complete else 'COMPLETED_WITH_REPRODUCTION_MISMATCH'
    if master.get('status') != expected_status:
        raise ValueError('Reported completed status disagrees with recomputed results')
    # Recompute the rank tables too; these are descriptive, not a new winner rule.
    rankings = {}
    for scope, prefix in [('pooled', ''), ('en', 'en_'), ('kk', 'kk_')]:
        rankings[scope] = {}
        for label, mode in [('logged_trainer', 'bf16'), ('fp32', 'fp32'), ('bf16', 'bf16')]:
            values = []
            for runid, report in reports.items():
                value = report['metrics'][mode][prefix + 'macro_f1']
                if label == 'logged_trainer':
                    value = master['runs'][runid]['logged_development_metrics'][prefix + 'macro_f1']
                values.append(dict(run=runid, macro_f1=value))
            rankings[scope][label] = sorted(values, key=lambda r: r['macro_f1'], reverse=True)
    assert_equal(rankings, master.get('rankings'), 'rankings')
    intervals = family_intervals(aligned_bf16, datasets['base'], rounds)
    report = dict(schema='round3-precision-return-verification-v1', status=expected_status,
                  verified='Canonical development alignment, source/score fingerprints, both numerical-mode metric arithmetic, original FP32 preservation and BF16 aggregate reproduction',
                  source_file_sha256={name: sha_bytes(data) for name, data in files.items()}, original_run_file_sha256=raw_hashes,
                  pinned_bundle_source_sha256=fingerprints, audit_script_sha256_reported=master['audit_script_sha256'], reported_environment=environment,
                  importer_script_sha256=audit.sha(pathlib.Path(__file__)),
                  local_analysis_helpers_sha256={name: audit.sha(ROOT/'scripts'/name) for name in ['audit_round3_precision.py', 'train_transformer.py', 'summarize_deadline_results.py']},
                  returned_json_files=len(files), test_partitions_read=False, model_weights_read=False,
                  archive_verification='Extracted JSON directory verified; no returned result ZIP supplied or verified',
                  original_trainer_per_item_predictions_available=False, original_trainer_per_item_identity_established=False,
                  total_run_example_predictions=sum(len(datasets[d][p]) for d in audit.RUNS.values() for p in audit.DEV_NAMES),
                  three_class_precision_flips=len(differences), binary_precision_flips=sum(r['binary_changed'] for r in differences),
                  runs=reports, bf16_family_bootstrap=intervals, limitations=LIMITS)
    return report, files, differences, metric_rows


def import_returned(source, bundle, originals, output, rounds=2000):
    output = pathlib.Path(output)
    if output.exists():
        raise ValueError('Choose a fresh versioned precision-verification output directory')
    if any(output.resolve().is_relative_to(pathlib.Path(path).resolve()) for path in [source, bundle, originals]):
        raise ValueError('Output must be outside all frozen/source directories')
    report, files, differences, metric_rows = verify_returned(source, bundle, originals, rounds)
    output.mkdir(parents=True)
    for name, data in files.items():
        path = output / 'returned' / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(data)
    audit.write(output / 'verification.json', report)
    for filename, rows in [('comparison.csv', metric_rows), ('prediction_differences.csv', differences)]:
        if not rows:
            continue
        with (output / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ['ROUND 3 — VERIFIED DEVELOPMENT PRECISION AUDIT', '',
             'Status: ' + report['status'], 'All 13 extracted return JSON files are archived byte-for-byte. No returned ZIP was verified.',
             'BF16 rerun aggregates match recorded Trainer metrics. Original Trainer per-item predictions remain unavailable.',
             'Original FP32 score partitions and logits are exactly preserved.',
             'BF16 versus FP32: %d three-class / %d binary label changes across %d run-example predictions.' % (report['three_class_precision_flips'], report['binary_precision_flips'], report['total_run_example_predictions']), '']
    for runid, result in report['runs'].items():
        b = result['metrics']['bf16']; f = result['metrics']['fp32']
        lines.append('%s: pooled F1 BF16 %.6f / FP32 %.6f; EN BF16 %.6f; silver KK BF16 %.6f.' % (runid, b['macro_f1'], f['macro_f1'], b['en_macro_f1'], b['kk_macro_f1']))
    lines += ['', 'Paired-family bootstrap: English additions minus base; BF16, 2,000 draws, seed 42.']
    for scope, interval in report['bf16_family_bootstrap'].items():
        lines.append('%s: delta %+.6f; 95%% interval [%+.6f, %+.6f].' % (scope, interval['point_delta'], *interval['ci95']))
    lines += ['', 'LIMITATIONS'] + ['- ' + text for text in LIMITS]
    (output / 'RESULT_REVIEW.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:13])); print('Saved:', output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=pathlib.Path)
    parser.add_argument('--bundle', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle')
    parser.add_argument('--originals', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle/round3_results (2)')
    parser.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/precision_verified')
    args = parser.parse_args(argv)
    import_returned(args.source, args.bundle, args.originals, args.out)


if __name__ == '__main__': main()
