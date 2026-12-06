"""Immutable CPU verification of the development-only speaker-role return.

No weights, CUDA, training corpora or historical test corpora are opened.
"""
import argparse
import copy
import csv
import json
import pathlib

import audit_round3_precision as audit
import import_round3_replication as replication
from import_round3_precision import assert_equal, strict_score_rows, sha_bytes
from import_round3_results import verify_run
from train_transformer import development_metrics

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = 'context_roles_base_s42'
BASE = 'data_base_s42'
SIDECAR = 'ROUND3_ROLE_CONTEXT_PLAN.json'
SIDECAR_SHA = '7ae472c3553772cfedb80c5efa76e890adc5bd19c731d68d602fec2a8e4c4f7b'
TOOLS_LEDGER = 'round3_role_context_tools_checksums.json'
TOOLS_LEDGER_SHA = '3c9310e8c2b42a0aae5ff303c3306d284642b6986bcb878647ae778f17221edd'
HELPER_SHA = 'fdf19d2f6d3f3c917daf9eb256d5a9f2e541ef1a4322f1ea6d07adc1ef85735d'
METRICS = replication.METRICS
RAW = replication.RAW
LIMITS = [
    'One seed selected after development screening; results use the same development set that selected checkpoints. They are exploratory, not independent confirmation or general architectural superiority.',
    'Role tags consume the same 256-token budget and change retained content. This experiment does not isolate pure speaker-role semantics.',
    'Source risk labels and silver Kazakh meaning remain incompletely reviewed; independent human review and fresh reviewed evaluation remain pending.',
    'Matching BF16 reproduces logged aggregate metrics; original Trainer per-item predictions are unavailable, so their per-item identity is not established.',
    'Model weights and checkpoint state remain on Windows. Their reported fingerprints are recorded, not independently replayed locally.',
    'Delivered role-helper bytes are verified, but its executed Windows SHA was not recorded in the return. The frozen c9ed88 training-runner SHA is recorded and verified.',
    'Only extracted development JSON/log files were supplied; the actual returned ZIP was not independently verified.',
    'Training-file fingerprints are checked against pinned metadata without opening training/test corpora. No training or GPU inference is performed here.',
    'Reported BF16 autocast is preserved; native BF16 support is false and no native-acceleration claim follows.',
    'Recorded resource peaks/timing describe the reported execution segment; they do not supply historical Model B training memory or reconstruct earlier resumed segments.',
]


def parse(data):
    return json.loads(data.decode('utf-8-sig'))


def expected_files():
    return {SIDECAR, 'parent_plan.json', 'summary.json',
            'completed_replication_reference.json', 'baseline_precision_audit_reference.json'} | {
                RUN + '/' + name for name in RAW + ['EXPORT_MANIFEST.json', 'dev_scores_fp32.json', 'dev_scores_bf16.json']}


def returned_files(source):
    source = pathlib.Path(source).resolve()
    if not source.is_dir():
        raise ValueError('Supply the extracted role-context result directory; no ZIP verification is implied')
    paths = {}
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Returned symlinks are not allowed')
        if not path.is_file() or path.name == '.DS_Store':
            continue
        name = path.relative_to(source).as_posix()
        if name not in expected_files():
            raise ValueError('Unexpected result file; only development JSON/log records are allowed: ' + name)
        if path.stat().st_size > 5_000_000:
            raise ValueError('Unexpectedly large result record')
        paths[name] = path
    if set(paths) != expected_files():
        raise ValueError('Expected all 14 compact role-context result records')
    return {name: path.read_bytes() for name, path in paths.items()}


def verify_trust(files, bundle, tools, precision, replicated):
    bundle, tools, precision, replicated = map(pathlib.Path, [bundle, tools, precision, replicated])
    if sha_bytes(files[SIDECAR]) != SIDECAR_SHA:
        raise ValueError('Returned role sidecar fingerprint differs')
    if files[SIDECAR] != (tools / SIDECAR).read_bytes():
        raise ValueError('Returned role sidecar differs from delivered tools')
    if audit.sha(tools / TOOLS_LEDGER) != TOOLS_LEDGER_SHA:
        raise ValueError('Delivered role-tool checksum ledger differs')
    checks = audit.load(tools / TOOLS_LEDGER)
    wanted = {SIDECAR, 'round3_role_context.py', '19_round3_role_context.ipynb', 'ROUND3_ROLE_CONTEXT_START.txt'}
    if set(checks) != wanted:
        raise ValueError('Delivered role-tool inventory differs')
    for name, digest in checks.items():
        if audit.sha(tools / name) != digest:
            raise ValueError('Delivered role-tool bytes differ: ' + name)
    if audit.sha(tools / 'round3_role_context.py') != HELPER_SHA:
        raise ValueError('Delivered role helper differs')
    parent, datasets, fingerprints = audit.verify_sources(bundle)
    if files['parent_plan.json'] != (bundle / 'plan.json').read_bytes():
        raise ValueError('Returned parent plan differs')
    sidecar = parse(files[SIDECAR])
    baseline_spec = next(r for r in parent['runs'] if r['id'] == BASE)
    expected = dict(baseline_spec, id=RUN, group='context', input_format='role_tags')
    if sidecar.get('schema') != 'round3-role-context-v1' or sidecar.get('run') != expected:
        raise ValueError('Only role input format may differ from the registered BASE seed42 protocol')
    if sidecar.get('parent_plan_sha256') != audit.FROZEN_PLAN_SHA:
        raise ValueError('Role-stage parent fingerprint differs')
    reference_names = {
        'baseline_precision_audit_reference.json': precision / 'comparison.json',
        'completed_replication_reference.json': replicated / 'returned/summary.json',
    }
    for name, path in reference_names.items():
        if files[name] != path.read_bytes():
            raise ValueError('Previously verified reference differs: ' + name)
    prior = parse(files['baseline_precision_audit_reference.json'])
    old_summary = parse(files['completed_replication_reference.json'])
    if (sha_bytes(files['baseline_precision_audit_reference.json']) != sidecar['precision_audit']['sha256']
            or prior.get('status') != 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS'
            or sha_bytes(files['completed_replication_reference.json']) != sidecar['completed_replication']['sha256']):
        raise ValueError('Passed precision/completed replication identity differs')
    verification = audit.load(replicated / 'verification.json')
    if (verification.get('sidecar_sha256') != replication.SIDECAR_SHA
            or verification.get('source_file_sha256', {}).get('summary.json') != sha_bytes(files['completed_replication_reference.json'])):
        raise ValueError('Completed replication verification identity differs')
    for dataset in ['base', 'en_plus']:
        for mode in ['selection_bf16', 'inference_fp32']:
            assert_equal(verification['groups'][dataset][mode], old_summary['groups'][dataset][mode], 'prior replication groups')
    frozen = audit.load(bundle / 'checksums.json')
    for name, digest in sidecar['dataset_sha256'].items():
        if name not in {'datasets/base/' + n for n in ['manifest.json', 'train_en.jsonl', 'train_silver.jsonl', 'dev_en.jsonl', 'dev_silver.jsonl']}:
            raise ValueError('Unexpected role-stage dataset path')
        if frozen.get(name) != digest:
            raise ValueError('Role-stage dataset fingerprint differs from frozen ledger')
        if name.endswith('manifest.json') or '/dev_' in name:
            if audit.sha(bundle / name) != digest:
                raise ValueError('Role-stage development/manifest bytes differ')
    return sidecar, parent, datasets['base'], fingerprints, prior


def verify_exports(payloads, metadata, run, summary, rows, raw_hashes, environment):
    if metadata.get('schema') != 'round3-role-context-export-v1':
        raise ValueError('Unexpected role-context export schema')
    if run.get('input_format') != 'role_tags':
        raise ValueError('Role-context run must retain role_tags preprocessing')
    for scores in payloads.values():
        if scores.get('input_format') != 'role_tags' or scores.get('context_policy') != 'head_tail' or scores.get('window_overlap') != 64:
            raise ValueError('Role score preprocessing differs')
        for items in scores.get('partitions', {}).values():
            if not isinstance(items, list) or any(not isinstance(row, dict) or set(row) != {'id', 'family', 'label', 'logits'} for row in items):
                raise ValueError('Score records must contain compact ID/family/label/logits only')
    # Reuse the shared identity, finite-value, precision and metric checks after
    # validating the role-specific schema; no returned payload is mutated.
    compatible = copy.deepcopy(metadata)
    compatible['schema'] = 'round3-seed-development-exports-v1'
    return replication.verify_exports(payloads, compatible, run, summary, rows, raw_hashes, environment, SIDECAR_SHA)


def predictions(aligned):
    return {part: [max(range(3), key=lambda i: values[i]) for values in aligned[part]] for part in audit.DEV_NAMES}


def paired_changes(rows, baseline, context, precision):
    changed = []
    for part in audit.DEV_NAMES:
        for row, before, after in zip(rows[part], baseline[part], context[part]):
            if before != after:
                changed.append(dict(precision=precision, partition=part, id=row['id'], family=row['family'],
                                    label=row['label'], baseline=before, role_context=after,
                                    baseline_correct=before == row['label'], role_context_correct=after == row['label'],
                                    binary_changed=(before != 0) != (after != 0)))
    return changed


def verify_returned(source, bundle, tools, precision, replicated):
    files = returned_files(source)
    sidecar, parent, rows, fingerprints, prior = verify_trust(files, bundle, tools, precision, replicated)
    raw = {name: parse(files[RUN + '/' + name]) for name in RAW if name.endswith('.json')}
    run, summary, logged, resource = [raw[name] for name in ['run.json', 'training_summary.json', 'validation_metrics.json', 'training_resources.json']]
    manifest_path = pathlib.Path(bundle) / 'datasets/base/manifest.json'
    report = verify_run(raw, sidecar['run'], audit.load(manifest_path), audit.sha(manifest_path), audit.FROZEN_SOURCES['train_transformer.py'])
    if (type(run.get('seed')) is not int or run['seed'] != 42 or run.get('classes') != audit.CLASSES
            or audit.suffix(run.get('data')) != 'base' or audit.suffix(run.get('output')) != RUN
            or resource.get('training_precision') != 'bf16'):
        raise ValueError('Role-run condition, seed, paths or precision differs')
    if audit.suffix(str(summary['best_model_checkpoint']).replace('\\', '/').rsplit('/', 1)[0]) != RUN:
        raise ValueError('Selected checkpoint belongs to another run')
    for name, version in run.get('packages', {}).items():
        expected = sidecar['environment']['torch'] if name == 'torch' else sidecar['environment']['packages'].get(name)
        if version != expected:
            raise ValueError('Training package environment differs: ' + name)
    recovery = replication.validate_resume(run, resource, RUN)
    metadata = parse(files[RUN + '/EXPORT_MANIFEST.json'])
    payloads = {mode: parse(files[RUN + '/dev_scores_' + mode + '.json']) for mode in ['fp32', 'bf16']}
    if set(metadata.get('output_sha256', {})) != {'dev_scores_fp32.json', 'dev_scores_bf16.json'}:
        raise ValueError('Unexpected score fingerprint inventory')
    for mode in payloads:
        filename = 'dev_scores_' + mode + '.json'
        if metadata['output_sha256'][filename] != sha_bytes(files[RUN + '/' + filename]):
            raise ValueError('Returned development score checksum differs')
    raw_hashes = {name: sha_bytes(files[RUN + '/' + name]) for name in RAW if name.endswith('.json')}
    metrics = verify_exports(payloads, metadata, run, summary, rows, raw_hashes, sidecar['environment'])
    comparison = dict(all_metrics_match_logged=all(abs(metrics['bf16'][key] - logged['eval_' + key]) <= 1e-10 for key in METRICS),
                      differences={key: metrics['bf16'][key] - logged['eval_' + key] for key in METRICS})
    assert_equal(comparison, metadata.get('bf16_vs_logged'), 'BF16/log reproduction')
    if not comparison['all_metrics_match_logged'] or metadata.get('status') != 'BF16_AGGREGATES_MATCH_LOGS':
        raise ValueError('Unresolved BF16 aggregate reproduction mismatch')
    baseline = prior['runs'][BASE]
    if sidecar['baseline']['source_sha256'] != baseline['source_sha256'] or sidecar['baseline']['model_weights_sha256'] != baseline['model_weights_sha256']:
        raise ValueError('Audited baseline metadata/weight identity differs')
    baseline_dir = pathlib.Path(replicated) / 'returned/seed42' / BASE
    base_raw = {}
    for name in ['run.json', 'training_summary.json', 'validation_metrics.json']:
        content = (baseline_dir / name).read_bytes()
        if sha_bytes(content) != baseline['source_sha256'][name]:
            raise ValueError('Previously verified baseline source changed: ' + name)
        base_raw[name] = parse(content)
    baseline_metrics, alignments, changes, mode_changes, reference_hashes = {}, {}, [], [], {}
    for mode in ['bf16', 'fp32']:
        path = pathlib.Path(precision) / BASE / ('dev_scores_' + mode + '.json')
        if audit.sha(path) != baseline['output_sha256'][path.name]:
            raise ValueError('Previously verified baseline scores changed')
        export = audit.load(path)
        strict_score_rows(export)
        aligned = audit.align_scores(export, rows, base_raw['run.json'], base_raw['training_summary.json'], baseline['model_weights_sha256'])
        baseline_metrics[mode] = development_metrics(aligned['dev_en'] + aligned['dev_silver'], rows['dev_en'] + rows['dev_silver'], audit.CLASSES)
        assert_equal(baseline_metrics[mode], baseline[mode + '_metrics'], 'prior baseline/' + mode)
        role_aligned = audit.align_scores(payloads[mode], rows, run, summary, metadata['model_weights_sha256'])
        base_predictions, role_predictions = predictions(aligned), predictions(role_aligned)
        alignments[mode] = role_predictions
        changes.extend(paired_changes(rows, base_predictions, role_predictions, mode))
        reference_hashes[path.name] = audit.sha(path)
    mode_changes = paired_changes(rows, alignments['fp32'], alignments['bf16'], 'BF16_minus_FP32_role_predictions')
    ledger = parse(files['summary.json'])
    if (ledger.get('schema') != 'round3-role-context-summary-v1' or ledger.get('sidecar_sha256') != SIDECAR_SHA
            or ledger.get('run_id') != RUN or ledger.get('status') != 'BF16_AGGREGATES_MATCH_LOGS'):
        raise ValueError('Returned role summary identity/status differs')
    assert_equal(ledger.get('baseline'), dict(run_id=BASE, selection_bf16=baseline_metrics['bf16'], inference_fp32=baseline_metrics['fp32']), 'summary/baseline')
    deltas = {}
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        assert_equal(metrics[mode], ledger.get(key), 'summary/' + key)
        deltas[key] = {metric: metrics[mode][metric] - baseline_metrics[mode][metric] for metric in METRICS}
        assert_equal(deltas[key], ledger.get('context_minus_baseline', {}).get(key), 'summary/delta/' + key)
    assert_equal(metrics['bf16'], ledger.get('inference_bf16'), 'summary/inference_bf16')
    report.update(resume=recovery,model_weights_sha256_reported=metadata['model_weights_sha256'], model_weights_locally_verified=False)
    return dict(schema='round3-role-context-verification-v1', status='Verified completed role-format run and both development numerical modes',
                source_file_sha256={name: sha_bytes(data) for name, data in files.items()}, source_inventory_files=len(files),
                importer_script_sha256=audit.sha(pathlib.Path(__file__)), sidecar_sha256=SIDECAR_SHA,
                delivered_helper_sha256=HELPER_SHA, executed_role_helper_sha256_recorded=False,
                training_runner_sha256=audit.FROZEN_SOURCES['train_transformer.py'], bundle_source_sha256=fingerprints,
                baseline_score_reference_sha256=reference_hashes, run=report, baseline=baseline_metrics, context=metrics,
                context_minus_baseline=deltas, role_fp32_bf16_prediction_flips=len(mode_changes),
                baseline_context_prediction_changes={mode: sum(r['precision'] == mode for r in changes) for mode in ['fp32', 'bf16']},
                truncation=dict(baseline_train=base_raw['run.json']['train_truncated'], context_train=run['train_truncated'],
                                baseline_dev=base_raw['run.json']['dev_truncated'], context_dev=run['dev_truncated']),
                test_partitions_read=False, training_corpora_read=False, model_weights_read=False,
                archive_verification='Extracted JSON/log directory only; no returned result ZIP supplied or verified', limitations=LIMITS), files, changes


def import_returned(source, bundle, tools, precision, replicated, out):
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError('Choose a fresh versioned role-context verification directory')
    if any(out.resolve().is_relative_to(pathlib.Path(path).resolve()) for path in [source, bundle, tools, precision, replicated]):
        raise ValueError('Output must be outside frozen/source directories')
    report, files, changes = verify_returned(source, bundle, tools, precision, replicated)
    out.mkdir(parents=True)
    for name, content in files.items():
        destination = out / 'returned' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(content)
    audit.write(out / 'verification.json', report)
    metric_rows = []
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        for scope, prefix in [('pooled', ''), ('en', 'en_'), ('silver_kk', 'kk_')]:
            for name in audit.METRIC_NAMES:
                metric = prefix + name
                metric_rows.append(dict(precision=mode, scope=scope, metric=name, baseline=report['baseline'][mode][metric],
                                        role_context=report['context'][mode][metric], delta=report['context_minus_baseline'][key][metric]))
    for name, rows in [('comparison.csv', metric_rows), ('prediction_changes.csv', changes)]:
        with (out / name).open('w', newline='') as stream:
            fields = list(rows[0]) if rows else ['precision','partition','id','family','label','baseline','role_context','baseline_correct','role_context_correct','binary_changed']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
    lines = ['ROUND 3 — VERIFIED SPEAKER-ROLE EXPERIMENT', '',
             'All 14 extracted result records archived byte-for-byte. Actual returned ZIP not independently verified.',
             'Full 1,000-update BASE seed42 budget and selected checkpoint checked; BF16 aggregates match logged values.',
             'Role tags change speaker markers and text retained within the same 256-token budget.', '']
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        lines.append(mode.upper() + ' — existing contents-only BASE -> role-tag BASE (one seed):')
        for prefix, title in [('', 'Pooled'), ('en_', 'English'), ('kk_', 'Silver Kazakh')]:
            old, new = report['baseline'][mode], report['context'][mode]
            lines.append('%s: risk F1 %.6f -> %.6f (%+.6f); binary F1 %.6f -> %.6f; attack misses %d -> %d; false alarms %d -> %d; SCAM recall %.4f -> %.4f.' % (
                title, old[prefix+'macro_f1'], new[prefix+'macro_f1'], new[prefix+'macro_f1']-old[prefix+'macro_f1'],
                old[prefix+'binary_macro_f1'],new[prefix+'binary_macro_f1'],old[prefix+'attack_misses'],new[prefix+'attack_misses'],
                old[prefix+'legitimate_false_alarms'],new[prefix+'legitimate_false_alarms'],old[prefix+'scam_recall'],new[prefix+'scam_recall']))
        lines.append('')
    lines.extend(['Truncated development inputs: %d -> %d of 1,607.' % (report['truncation']['baseline_dev'],report['truncation']['context_dev']),
                  'Role-model FP32/BF16 class-prediction flips: %d.' % report['role_fp32_bf16_prediction_flips'],
                  'Observed resource segment: %.2f min, allocated %.2f MiB, reserved %.2f MiB.' % (
                      report['run']['resources']['wall_minutes'],report['run']['resources']['allocated_MiB'],report['run']['resources']['reserved_MiB']),
                  '', 'INTERPRETATION',
                  'Role tags did not improve this single-seed three-class development comparison. Lower attack misses come with more false alarms; silver-Kazakh binary F1 and strict SCAM recall are also lower.',
                  'Keep the contents-only baseline as the current context reference. These observations do not prove that all role-aware models are worse.',
                  '', 'LIMITATIONS'] + ['- ' + line for line in LIMITS])
    (out / 'RESULT_REVIEW.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:16]));print('Saved:', out)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=pathlib.Path)
    p.add_argument('--bundle', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle')
    p.add_argument('--tools', type=pathlib.Path, default=ROOT / 'data/round3_role_context_tools')
    p.add_argument('--precision', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/precision_verified/returned')
    p.add_argument('--replicated', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/replication_verified')
    p.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/role_context_verified')
    args = p.parse_args(argv)
    import_returned(args.source, args.bundle, args.tools, args.precision, args.replicated, args.out)


if __name__ == '__main__':
    main()
