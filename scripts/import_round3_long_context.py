"""Immutable CPU verification of the max512 development run and its memory smoke.

No weights, CUDA, training corpora or historical test corpora are opened.
"""
import argparse
import copy
import csv
import json
import math
import pathlib

import audit_round3_precision as audit
import import_round3_replication as replication
import import_round3_role_context as role
from import_round3_precision import assert_equal, strict_score_rows, sha_bytes
from import_round3_results import verify_run
from train_transformer import development_metrics

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUN = 'context_long512_base_s42'
BASE = 'data_base_s42'
SIDECAR = 'ROUND3_LONG_CONTEXT_PLAN.json'
SIDECAR_SHA = 'fc722abdde7f3a21678b556d12816fdeb3872506dfef38bd891dce8c248887b2'
TOOLS_LEDGER = 'round3_long_context_tools_checksums.json'
TOOLS_LEDGER_SHA = 'ce0fb1a24762724ba2c0a8bb8baf586ee7ebdba18714b7f95debc2f369c89498'
HELPER_SHA = '6c35ed4b579d2e7ac030295afb31e43ead102998faf3d589554e0d716571ec0c'
METRICS = replication.METRICS
RAW = replication.RAW
LIMITS = [
    'One seed selected after development screening; results use the same development set that selected checkpoints. They are exploratory, not independent confirmation or general architectural superiority.',
    'Only maximum length changes from256 to512 versus BASE seed42, but matched updates do not match retained tokens, FLOPs, runtime or optimization trajectories. Head+tail still omits middle content beyond the cap.',
    'Source risk labels and silver Kazakh meaning remain incompletely reviewed; independent human review and fresh reviewed evaluation remain pending.',
    'Matching BF16 reproduces logged aggregate metrics; original Trainer per-item predictions are unavailable, so their per-item identity is not established.',
    'Model weights and checkpoint state remain on Windows. Their reported fingerprints are recorded, not independently replayed locally.',
    'Delivered/executed stage-helper and frozen-export-helper fingerprints match recorded values; this is metadata/source verification, not a replay or independent hardware attestation.',
    'Only extracted development JSON/log files were supplied; the actual returned ZIP was not independently verified.',
    'Training-file fingerprints are checked against pinned metadata without opening training/test corpora. No training or GPU inference is performed here.',
    'Reported BF16 autocast is preserved; native BF16 support is false and no native-acceleration claim follows.',
    'Recorded resource peaks/timing describe the reported execution segment; they do not supply historical Model B training memory or reconstruct earlier resumed segments.',
    'The reported smoke input audit confirms512-token shapes in training and validation. Its source-text token lengths are not independently replayed because training corpora are not opened.',
]


def parse(data):
    return json.loads(data.decode('utf-8-sig'))


def expected_files():
    return {SIDECAR, 'parent_plan.json', 'summary.json', 'smoke_status.json', 'role_parent_plan.json',
            'completed_role_reference.json', 'completed_replication_reference.json', 'baseline_precision_audit_reference.json'} | {
                RUN + '/' + name for name in RAW + ['EXPORT_MANIFEST.json', 'dev_scores_fp32.json', 'dev_scores_bf16.json']} | {
                'smoke/' + name for name in RAW + ['SMOKE_INPUT_AUDIT.json']}


def returned_files(source):
    source = pathlib.Path(source).resolve()
    if not source.is_dir():
        raise ValueError('Supply the extracted long-context result directory; no ZIP verification is implied')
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
        raise ValueError('Expected all 24 compact long-context result records')
    return {name: path.read_bytes() for name, path in paths.items()}


def verify_trust(files, bundle, tools, precision, replicated, reviewed_role):
    bundle, tools, precision, replicated, reviewed_role = map(pathlib.Path, [bundle, tools, precision, replicated, reviewed_role])
    if sha_bytes(files[SIDECAR]) != SIDECAR_SHA:
        raise ValueError('Returned long-context sidecar fingerprint differs')
    if files[SIDECAR] != (tools / SIDECAR).read_bytes():
        raise ValueError('Returned long-context sidecar differs from delivered tools')
    if audit.sha(tools / TOOLS_LEDGER) != TOOLS_LEDGER_SHA:
        raise ValueError('Delivered long-context checksum ledger differs')
    checks = audit.load(tools / TOOLS_LEDGER)
    wanted = {SIDECAR, 'round3_long_context.py', '20_round3_long_context.ipynb', 'ROUND3_LONG_CONTEXT_START.txt'}
    if set(checks) != wanted:
        raise ValueError('Delivered long-context tool inventory differs')
    for name, digest in checks.items():
        if audit.sha(tools / name) != digest:
            raise ValueError('Delivered long-context tool bytes differ: ' + name)
    if audit.sha(tools / 'round3_long_context.py') != HELPER_SHA:
        raise ValueError('Delivered long-context helper differs')
    parent, datasets, fingerprints = audit.verify_sources(bundle)
    if files['parent_plan.json'] != (bundle / 'plan.json').read_bytes():
        raise ValueError('Returned parent plan differs')
    sidecar = parse(files[SIDECAR])
    baseline_spec = next(r for r in parent['runs'] if r['id'] == BASE)
    expected = dict(baseline_spec, id=RUN, group='context', max_length=512)
    if sidecar.get('schema') != 'round3-long-context-v1' or sidecar.get('run') != expected:
        raise ValueError('Only max_length512 may differ from the registered contents-only BASE seed42 protocol')
    if sidecar.get('parent_plan_sha256') != audit.FROZEN_PLAN_SHA:
        raise ValueError('Long-context parent fingerprint differs')
    reference_names = {
        'baseline_precision_audit_reference.json': precision / 'comparison.json',
        'completed_replication_reference.json': replicated / 'returned/summary.json',
        'completed_role_reference.json': reviewed_role / 'returned/summary.json',
        'role_parent_plan.json': reviewed_role / 'returned/ROUND3_ROLE_CONTEXT_PLAN.json',
    }
    for name, path in reference_names.items():
        if files[name] != path.read_bytes():
            raise ValueError('Previously verified reference differs: ' + name)
    prior = parse(files['baseline_precision_audit_reference.json'])
    old_summary = parse(files['completed_replication_reference.json'])
    if (sha_bytes(files['baseline_precision_audit_reference.json']) != sidecar['precision_audit']['sha256']
            or prior.get('status') != 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS'
            or sha_bytes(files['completed_replication_reference.json']) != sidecar['completed_replication']['sha256']
            or sha_bytes(files['completed_role_reference.json']) != sidecar['completed_role']['sha256']
            or sha_bytes(files['role_parent_plan.json']) != role.SIDECAR_SHA):
        raise ValueError('Passed precision/completed replication identity differs')
    verification = audit.load(replicated / 'verification.json')
    if (verification.get('sidecar_sha256') != replication.SIDECAR_SHA
            or verification.get('source_file_sha256', {}).get('summary.json') != sha_bytes(files['completed_replication_reference.json'])):
        raise ValueError('Completed replication verification identity differs')
    for dataset in ['base', 'en_plus']:
        for mode in ['selection_bf16', 'inference_fp32']:
            assert_equal(verification['groups'][dataset][mode], old_summary['groups'][dataset][mode], 'prior replication groups')
    prior_role = audit.load(reviewed_role / 'verification.json')
    role_summary = parse(files['completed_role_reference.json'])
    if (prior_role.get('sidecar_sha256') != role.SIDECAR_SHA
            or prior_role.get('source_file_sha256', {}).get('summary.json') != sha_bytes(files['completed_role_reference.json'])
            or role_summary.get('status') != 'BF16_AGGREGATES_MATCH_LOGS' or role_summary.get('run_id') != role.RUN):
        raise ValueError('Previously verified role comparison identity differs')
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        assert_equal(prior_role['context'][mode], role_summary[key], 'prior role metrics/' + mode)
    prior_tools = {**{name: ROOT/'data/round3_replication_tools'/name for name in ['replicate_round3.py','ROUND3_REPLICATION_PLAN.json','round3_replication_tools_checksums.json']},
                   **{name: ROOT/'data/round3_role_context_tools'/name for name in ['round3_role_context.py','ROUND3_ROLE_CONTEXT_PLAN.json','round3_role_context_tools_checksums.json']}}
    if set(sidecar.get('prior_stage_source_sha256', {})) != set(prior_tools):
        raise ValueError('Prior-stage source inventory differs')
    for name, path in prior_tools.items():
        if audit.sha(path) != sidecar['prior_stage_source_sha256'][name]:
            raise ValueError('Prior-stage delivered source differs: ' + name)
    frozen = audit.load(bundle / 'checksums.json')
    for name, digest in sidecar['dataset_sha256'].items():
        if name not in {'datasets/base/' + n for n in ['manifest.json', 'train_en.jsonl', 'train_silver.jsonl', 'dev_en.jsonl', 'dev_silver.jsonl']}:
            raise ValueError('Unexpected long-context dataset path')
        if frozen.get(name) != digest:
            raise ValueError('Long-context dataset fingerprint differs from frozen ledger')
        if name.endswith('manifest.json') or '/dev_' in name:
            if audit.sha(bundle / name) != digest:
                raise ValueError('Long-context development/manifest bytes differ')
    return sidecar, parent, datasets['base'], fingerprints, prior


def verify_exports(payloads, metadata, run, summary, rows, raw_hashes, environment):
    if metadata.get('schema') != 'round3-seed-development-exports-v1' or metadata.get('run_id') != RUN:
        raise ValueError('Unexpected long-context export schema/run')
    if (metadata.get('executed_stage_helper_sha256') != HELPER_SHA
            or metadata.get('frozen_export_helper_sha256') != replication.DELIVERED_HELPER_SHA):
        raise ValueError('Executed stage/export helper fingerprint differs')
    if run.get('input_format') != 'contents' or run.get('max_length') != 512:
        raise ValueError('Long-context run must retain contents-only max_length512 preprocessing')
    for scores in payloads.values():
        if scores.get('input_format') != 'contents' or scores.get('context_policy') != 'head_tail' or scores.get('window_overlap') != 64:
            raise ValueError('Long-context score preprocessing differs')
        for items in scores.get('partitions', {}).values():
            if not isinstance(items, list) or any(not isinstance(row, dict) or set(row) != {'id', 'family', 'label', 'logits'} for row in items):
                raise ValueError('Score records must contain compact ID/family/label/logits only')
    return replication.verify_exports(payloads, metadata, run, summary, rows, raw_hashes, environment, SIDECAR_SHA)


def verify_packages(run, environment):
    expected = dict(environment['packages'], torch=environment['torch'])
    packages = run.get('packages', {})
    if set(packages) != {'torch','transformers','accelerate','scikit-learn'} or any(packages[k] != expected[k] for k in packages):
        raise ValueError('Training package environment differs')


def verify_smoke(files, spec, manifest_sha, environment):
    """Verify recorded smoke gate and shapes without reading training examples."""
    status, shape = parse(files['smoke_status.json']), parse(files['smoke/SMOKE_INPUT_AUDIT.json'])
    raw = {name: parse(files['smoke/' + name]) for name in RAW if name.endswith('.json')}
    run, summary, resource = [raw[name] for name in ['run.json','training_summary.json','training_resources.json']]
    if (status.get('schema') != 'round3-long-smoke-status-v1' or status.get('status') != 'PASSED'
            or status.get('sidecar_sha256') != SIDECAR_SHA or status.get('executed_stage_helper_sha256') != HELPER_SHA
            or status.get('input_audit_sha256') != sha_bytes(files['smoke/SMOKE_INPUT_AUDIT.json'])
            or status.get('full_training_allowed') is not True):
        raise ValueError('A passed, source-matched smoke gate is required')
    expected = dict(spec, max_updates=2, eval_every_updates=1, warmup_updates=0)
    if run.get('command') != 'train' or run.get('smoke') is not True or run.get('resume') is not None:
        raise ValueError('Expected a fresh two-update smoke run')
    for key, value in expected.items():
        if key not in ['id','dataset','group'] and run.get(key) != value:
            raise ValueError('Smoke differs from max512 specification: ' + key)
    if (run.get('runner_script_sha256') != audit.FROZEN_SOURCES['train_transformer.py']
            or run.get('manifest_sha256') != manifest_sha or run.get('requested_model_revision') != spec['model_revision']
            or run.get('classes') != audit.CLASSES or audit.suffix(run.get('data')) != 'base'
            or str(run.get('output','')).replace('\\','/').split('/')[-2:] != ['round3_replication_smoke',RUN]):
        raise ValueError('Smoke model/source/data/output identity differs')
    verify_packages(run, environment)
    schedule=dict(max_steps=2,eval_strategy='steps',eval_steps=1,save_steps=1,warmup_steps=0,warmup_ratio=0.,learning_rate=spec['learning_rate'],lr_scheduler_type='linear')
    if run.get('training_protocol') != schedule or (run.get('train_rows'),run.get('dev_rows'),run.get('train_windows'),run.get('dev_windows')) != (32,16,32,16):
        raise ValueError('Smoke schedule/counts differ')
    if (summary.get('completed') is not True or summary.get('global_step') != 2 or summary.get('actual_optimizer_updates') != 2
            or summary.get('configured_max_updates') != 2 or summary.get('stopped_before_budget') is not False
            or summary.get('selection_unit') != 'conversation'):
        raise ValueError('Incomplete two-update smoke')
    if shape.get('schema') != 'round3-long-smoke-input-v1' or shape.get('max_length') != 512 or shape.get('special_tokens') != 2:
        raise ValueError('Smoke input shape audit differs')
    if set(shape.get('parts',{})) != {'train','dev'}:
        raise ValueError('Both smoke input phases are required')
    for phase, count in [('train',32),('dev',16)]:
        part=shape['parts'][phase]
        if (part.get('rows') != count or part.get('max_encoded_length') != 512 or part.get('inputs_at_512') != count
                or type(part.get('max_text_tokens')) is not int or part['max_text_tokens'] <= 510
                or run.get(phase+'_truncated') != count or run.get(phase+'_over_budget') != count):
            raise ValueError('Smoke must exercise capped512 inputs in both phases')
    evaluations, restored, finished = {}, [], False
    for point in raw['training_log.json']:
        if any(isinstance(v,float) and not math.isfinite(v) for v in point.values()):
            raise ValueError('Nonfinite smoke history')
        if 'train_runtime' in point: finished=True
        if 'eval_macro_f1' in point:
            step=point.get('step')
            if step in evaluations:
                if not finished or step != 2:raise ValueError('Unexpected smoke duplicate evaluation')
                restored.append(point)
            else:evaluations[step]=point
    if set(evaluations) != {1,2}:
        raise ValueError('Smoke must evaluate at both optimizer updates')
    best=max(evaluations.values(),key=lambda p:p['eval_macro_f1'])
    prefix=str(summary.get('best_model_checkpoint','')).replace('\\','/').split('/')[-3:]
    if prefix != ['round3_replication_smoke',RUN,'checkpoint-'+str(best['step'])] or abs(summary.get('best_metric',-1)-best['eval_macro_f1']) > 1e-10:
        raise ValueError('Smoke checkpoint selection differs')
    from import_round3_results import metric_values, close
    if (not restored or metric_values(raw['validation_metrics.json']) != metric_values(best)
            or metric_values(restored[-1]) != metric_values(best)):
        raise ValueError('Smoke restored validation differs')
    if (resource.get('training_precision') != 'bf16' or resource.get('resumed_segment') is not False
            or resource.get('gpu') != environment['gpu']):
        raise ValueError('Smoke precision/resource identity differs')
    allocated,reserved=resource.get('peak_allocated_bytes'),resource.get('peak_reserved_bytes')
    if type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved:
        raise ValueError('Invalid smoke memory peaks')
    runtime=[p['train_runtime'] for p in raw['training_log.json'] if 'train_runtime' in p]
    wall=resource.get('synchronized_wall_seconds')
    if (len(runtime)!=1 or not close(runtime[0],resource.get('trainer_runtime_seconds'))
            or type(wall) not in [int,float] or not math.isfinite(wall) or wall<=0):
        raise ValueError('Invalid smoke runtime')
    return dict(status=status['status'],updates=2,validation_updates=[1,2],selected_checkpoint=prefix[-1],
                training_cap=512,validation_cap=512,executed_helper_sha256=HELPER_SHA,
                source_tokenization_independently_replayed=False,resources=resource)


def predictions(aligned):
    return {part: [max(range(3), key=lambda i: values[i]) for values in aligned[part]] for part in audit.DEV_NAMES}


def paired_changes(rows, baseline, context, precision):
    changed = []
    for part in audit.DEV_NAMES:
        for row, before, after in zip(rows[part], baseline[part], context[part]):
            if before != after:
                changed.append(dict(precision=precision, partition=part, id=row['id'], family=row['family'],
                                    label=row['label'], baseline=before, long_context=after,
                                    baseline_correct=before == row['label'], long_context_correct=after == row['label'],
                                    binary_changed=(before != 0) != (after != 0)))
    return changed


def verify_returned(source, bundle, tools, precision, replicated, reviewed_role):
    files = returned_files(source)
    sidecar, parent, rows, fingerprints, prior = verify_trust(files, bundle, tools, precision, replicated, reviewed_role)
    raw = {name: parse(files[RUN + '/' + name]) for name in RAW if name.endswith('.json')}
    run, summary, logged, resource = [raw[name] for name in ['run.json', 'training_summary.json', 'validation_metrics.json', 'training_resources.json']]
    manifest_path = pathlib.Path(bundle) / 'datasets/base/manifest.json'
    report = verify_run(raw, sidecar['run'], audit.load(manifest_path), audit.sha(manifest_path), audit.FROZEN_SOURCES['train_transformer.py'])
    if (type(run.get('seed')) is not int or run['seed'] != 42 or run.get('classes') != audit.CLASSES
            or audit.suffix(run.get('data')) != 'base' or audit.suffix(run.get('output')) != RUN
            or resource.get('training_precision') != 'bf16'):
        raise ValueError('Long-run condition, seed, paths or precision differs')
    if audit.suffix(str(summary['best_model_checkpoint']).replace('\\', '/').rsplit('/', 1)[0]) != RUN:
        raise ValueError('Selected checkpoint belongs to another run')
    verify_packages(run, sidecar['environment'])
    smoke = verify_smoke(files, sidecar['run'], audit.sha(manifest_path), sidecar['environment'])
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
    mode_changes = paired_changes(rows, alignments['fp32'], alignments['bf16'], 'BF16_minus_FP32_long_predictions')
    ledger = parse(files['summary.json'])
    if (ledger.get('schema') != 'round3-long-context-summary-v1' or ledger.get('sidecar_sha256') != SIDECAR_SHA
            or ledger.get('run_id') != RUN or ledger.get('status') != 'BF16_AGGREGATES_MATCH_LOGS'):
        raise ValueError('Returned long-context summary identity/status differs')
    assert_equal(ledger.get('baseline'), dict(run_id=BASE, selection_bf16=baseline_metrics['bf16'], inference_fp32=baseline_metrics['fp32']), 'summary/baseline')
    deltas = {}
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        assert_equal(metrics[mode], ledger.get(key), 'summary/' + key)
        deltas[key] = {metric: metrics[mode][metric] - baseline_metrics[mode][metric] for metric in METRICS}
        assert_equal(deltas[key], ledger.get('long_minus_baseline', {}).get(key), 'summary/delta/' + key)
    assert_equal(metrics['bf16'], ledger.get('inference_bf16'), 'summary/inference_bf16')
    assert_equal(ledger.get('smoke'), parse(files['smoke_status.json']), 'summary/smoke status')
    report.update(resume=recovery,model_weights_sha256_reported=metadata['model_weights_sha256'], model_weights_locally_verified=False)
    return dict(schema='round3-long-context-verification-v1', status='Verified passed512 smoke, completed max512 run and both development numerical modes',
                source_file_sha256={name: sha_bytes(data) for name, data in files.items()}, source_inventory_files=len(files),
                importer_script_sha256=audit.sha(pathlib.Path(__file__)), sidecar_sha256=SIDECAR_SHA,
                delivered_helper_sha256=HELPER_SHA, executed_stage_helper_sha256_recorded=True, executed_stage_helper_sha256=HELPER_SHA, frozen_export_helper_sha256=replication.DELIVERED_HELPER_SHA,
                training_runner_sha256=audit.FROZEN_SOURCES['train_transformer.py'], bundle_source_sha256=fingerprints,
                baseline_score_reference_sha256=reference_hashes, run=report, smoke=smoke, baseline=baseline_metrics, context=metrics,
                context_minus_baseline=deltas, long_fp32_bf16_prediction_flips=len(mode_changes),
                baseline_context_prediction_changes={mode: sum(r['precision'] == mode for r in changes) for mode in ['fp32', 'bf16']},
                truncation=dict(baseline_train=base_raw['run.json']['train_truncated'], context_train=run['train_truncated'],
                                baseline_dev=base_raw['run.json']['dev_truncated'], context_dev=run['dev_truncated']),
                test_partitions_read=False, training_corpora_read=False, model_weights_read=False,
                archive_verification='Extracted JSON/log directory only; no returned result ZIP supplied or verified', limitations=LIMITS), files, changes


def import_returned(source, bundle, tools, precision, replicated, reviewed_role, out):
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError('Choose a fresh versioned role-context verification directory')
    if any(out.resolve().is_relative_to(pathlib.Path(path).resolve()) for path in [source, bundle, tools, precision, replicated, reviewed_role]):
        raise ValueError('Output must be outside frozen/source directories')
    report, files, changes = verify_returned(source, bundle, tools, precision, replicated, reviewed_role)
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
                                        long_context=report['context'][mode][metric], delta=report['context_minus_baseline'][key][metric]))
    for name, rows in [('comparison.csv', metric_rows), ('prediction_changes.csv', changes)]:
        with (out / name).open('w', newline='') as stream:
            fields = list(rows[0]) if rows else ['precision','partition','id','family','label','baseline','long_context','baseline_correct','long_context_correct','binary_changed']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader();writer.writerows(rows)
    lines = ['ROUND 3 — VERIFIED MAX512 CONTEXT EXPERIMENT', '',
             'All 24 extracted result records archived byte-for-byte. Actual returned ZIP not independently verified.',
             'Full 1,000-update BASE seed42 budget and selected checkpoint checked; BF16 aggregates match logged values.',
             'The passed two-update smoke exercised reported512-token shapes in training and validation. Only maximum length changes from256 to512 for contents-only BASE seed42.', '']
    for mode, key in [('bf16', 'selection_bf16'), ('fp32', 'inference_fp32')]:
        lines.append(mode.upper() + ' — existing contents-only max256 BASE -> max512 BASE (one seed):')
        for prefix, title in [('', 'Pooled'), ('en_', 'English'), ('kk_', 'Silver Kazakh')]:
            old, new = report['baseline'][mode], report['context'][mode]
            lines.append('%s: risk F1 %.6f -> %.6f (%+.6f); binary F1 %.6f -> %.6f; attack misses %d -> %d; false alarms %d -> %d; SCAM recall %.4f -> %.4f.' % (
                title, old[prefix+'macro_f1'], new[prefix+'macro_f1'], new[prefix+'macro_f1']-old[prefix+'macro_f1'],
                old[prefix+'binary_macro_f1'],new[prefix+'binary_macro_f1'],old[prefix+'attack_misses'],new[prefix+'attack_misses'],
                old[prefix+'legitimate_false_alarms'],new[prefix+'legitimate_false_alarms'],old[prefix+'scam_recall'],new[prefix+'scam_recall']))
        lines.append('')
    lines.extend(['Truncated development inputs: %d -> %d of 1,607.' % (report['truncation']['baseline_dev'],report['truncation']['context_dev']),
                  'Max512-model FP32/BF16 class-prediction flips: %d.' % report['long_fp32_bf16_prediction_flips'],
                  'Observed resource segment: %.2f min, allocated %.2f MiB, reserved %.2f MiB.' % (
                      report['run']['resources']['wall_minutes'],report['run']['resources']['allocated_MiB'],report['run']['resources']['reserved_MiB']),
                  '', 'INTERPRETATION',
                  'Max512 did not improve this single-seed development comparison: pooled/EN/silver-Kazakh three-class F1 and binary F1 are lower, with more pooled misses and false alarms. Exact silver-Kazakh SCAM recall is higher; this does not offset the wider error increase.',
                  'Keep the original contents-only max256 baseline as the current context reference. These observations do not prove that longer context is generally harmful or establish the cause of the optimization difference.',
                  '', 'LIMITATIONS'] + ['- ' + line for line in LIMITS])
    (out / 'RESULT_REVIEW.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:16]));print('Saved:', out)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=pathlib.Path)
    p.add_argument('--bundle', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle')
    p.add_argument('--tools', type=pathlib.Path, default=ROOT / 'data/round3_long_context_tools')
    p.add_argument('--precision', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/precision_verified/returned')
    p.add_argument('--replicated', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/replication_verified')
    p.add_argument('--reviewed-role', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/role_context_verified')
    p.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/long_context_verified')
    args = p.parse_args(argv)
    import_returned(args.source, args.bundle, args.tools, args.precision, args.replicated, args.reviewed_role, args.out)


if __name__ == '__main__':
    main()
