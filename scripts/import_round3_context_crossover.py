"""Immutable CPU verification of all eight development context-crossover cells.

Reads pinned source/metadata and canonical development rows only. Never loads
weights, initializes CUDA, opens training/test corpora or updates parameters.
"""
import argparse
import csv
import json
import math
import pathlib

import audit_round3_precision as audit
import import_round3_long_context as long_import
import import_round3_replication as replication
import round3_context_crossover as crossover
from import_round3_precision import assert_equal, require_hash, sha_bytes
from import_round3_results import verify_run
from train_transformer import development_metrics, read

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIDECAR = 'ROUND3_CONTEXT_CROSSOVER_PLAN.json'
SIDECAR_SHA = '49fae456089f1c3f18077f62b3fa2b8a615051f5ba8c50019b277d6c85eee8c0'
TOOLS_LEDGER = 'round3_context_crossover_tools_checksums.json'
TOOLS_LEDGER_SHA = 'f95c48e165fb828309851dba98067b47bb4bdc917c8315520514956c61fb1d85'
HELPER_SHA = '6cd0320f48f15153c3e8f6c8845e3b58c6907ec0cd2693bf28dddbeb3fb14861'
MODELS = ['base256', 'long512']
MODES = ['fp32', 'bf16']
METRICS = replication.METRICS
BASE_META = ['run.json', 'training_summary.json', 'training_resources.json',
             'validation_metrics.json', 'training_log.json', 'config.json']
LONG_META = BASE_META[:-1]
LIMITS = [
    'Two fitted seed42 models and a repeatedly consulted development split: descriptive input-budget sensitivity, not independent evaluation or a model-selection claim.',
    'Within-checkpoint cap changes hold weights fixed but change retained text and token positions. Across-checkpoint comparisons include training trajectories and checkpoint selection; they are not a causal training-length estimate across seeds.',
    'All four native forward evaluations reproduce saved exported classes and aggregate metrics. Original Trainer per-item predictions were not retained, so their identity is not established.',
    'FP32 and BF16 remain separate; matching native metrics do not establish calibration or native BF16 acceleration.',
    'Source labels and silver Kazakh meaning remain incompletely reviewed. Independent label/translation review and fresh reviewed evaluation remain pending.',
    'Returned hashes and metadata identify Windows weights/tokenizers but those files were not loaded or independently replayed locally. Recorded execution/source fingerprints are not hardware attestation.',
    'Token counts are checked for canonical counts, cross-cell consistency and native-run truncation totals, without independently rerunning tokenizer assets.',
    'Only extracted JSON/log records were supplied; no returned result ZIP was independently verified.',
    'Inference timings include tokenization and allocator state. They are not training costs or a warmed latency benchmark and do not replace historical Model B measurements.',
]


def parse(data):
    return json.loads(data.decode('utf-8-sig'))


def cell_names():
    return {crossover.cell_id(model, cap, mode) for model in MODELS for cap in [256, 512] for mode in MODES}


def expected_files():
    names = {SIDECAR, 'parent_plan.json', 'outputs/report.json', 'outputs/console.log',
             'references/precision_audit.json', 'references/long_context_summary.json'}
    names |= {'outputs/' + name + '.json' for name in cell_names()}
    names |= {'native_references/' + model + '_' + mode + '.json' for model in MODELS for mode in MODES}
    names |= {'source_metadata/' + model + '/' + name for model, fields in [('base256', BASE_META), ('long512', LONG_META)] for name in fields}
    return names


def returned_files(source):
    source = pathlib.Path(source).resolve()
    if not source.is_dir():
        raise ValueError('Supply the extracted crossover-results folder; no ZIP verification is implied')
    paths = {}
    for path in source.rglob('*'):
        if path.is_symlink():
            raise ValueError('Returned symlinks are not allowed')
        if not path.is_file() or path.name == '.DS_Store':
            continue
        name = path.relative_to(source).as_posix()
        if name not in expected_files():
            raise ValueError('Unexpected result file; only compact development JSON/log records are accepted: ' + name)
        if path.stat().st_size > 5_000_000:
            raise ValueError('Unexpectedly large result record')
        paths[name] = path
    if set(paths) != expected_files():
        raise ValueError('Expected all 29 crossover result records, including eight score cells')
    return {name: path.read_bytes() for name, path in paths.items()}


def verify_trust(files, bundle, tools, precision, verified_long):
    bundle, tools, precision, verified_long = map(pathlib.Path, [bundle, tools, precision, verified_long])
    if sha_bytes(files[SIDECAR]) != SIDECAR_SHA or files[SIDECAR] != (tools / SIDECAR).read_bytes():
        raise ValueError('Returned crossover sidecar differs from the delivered fingerprint')
    if audit.sha(tools / TOOLS_LEDGER) != TOOLS_LEDGER_SHA:
        raise ValueError('Delivered crossover checksum ledger differs')
    checks = audit.load(tools / TOOLS_LEDGER)
    if set(checks) != {SIDECAR, 'round3_context_crossover.py', '21_round3_context_crossover.ipynb', 'ROUND3_CONTEXT_CROSSOVER_START.txt'}:
        raise ValueError('Delivered crossover tool inventory differs')
    for name, digest in checks.items():
        if audit.sha(tools / name) != digest:
            raise ValueError('Delivered crossover tool bytes differ: ' + name)
    if audit.sha(tools / 'round3_context_crossover.py') != HELPER_SHA or audit.sha(pathlib.Path(crossover.__file__)) != HELPER_SHA:
        raise ValueError('Delivered/local crossover verification helper differs')
    if audit.sha(bundle / 'plan.json') != audit.FROZEN_PLAN_SHA or audit.sha(bundle / 'checksums.json') != audit.FROZEN_CHECKSUMS_SHA:
        raise ValueError('Original frozen parent/checksum ledger differs')
    if files['parent_plan.json'] != (bundle / 'plan.json').read_bytes():
        raise ValueError('Returned parent plan differs')
    plan, parent = parse(files[SIDECAR]), audit.load(bundle / 'plan.json')
    if plan.get('schema') != 'round3-context-crossover-v1' or list(plan.get('models', {})) != MODELS:
        raise ValueError('Unexpected crossover model inventory')
    sources = {name: bundle / name for name in ['plan.json', 'checksums.json', *audit.FROZEN_SOURCES]}
    sources.update({name: ROOT / 'data/round3_replication_tools' / name for name in ['replicate_round3.py', 'ROUND3_REPLICATION_PLAN.json', 'round3_replication_tools_checksums.json']})
    sources.update({name: ROOT / 'data/round3_long_context_tools' / name for name in ['round3_long_context.py', 'ROUND3_LONG_CONTEXT_PLAN.json', 'round3_long_context_tools_checksums.json']})
    if set(plan['source_sha256']) != set(sources):
        raise ValueError('Pinned source inventory differs')
    for name, path in sources.items():
        if audit.sha(path) != plan['source_sha256'][name]:
            raise ValueError('Pinned source differs: ' + name)
    for name, digest in audit.FROZEN_SOURCES.items():
        if plan['source_sha256'][name] != digest:
            raise ValueError('Original c9 source fingerprint differs')
    wanted_dev = {'datasets/base/' + name for name in ['manifest.json', 'dev_en.jsonl', 'dev_silver.jsonl']}
    frozen = audit.load(bundle / 'checksums.json')
    if set(plan['development_sha256']) != wanted_dev:
        raise ValueError('Only canonical BASE development files may be opened')
    for name, digest in plan['development_sha256'].items():
        if frozen.get(name) != digest or audit.sha(bundle / name) != digest:
            raise ValueError('Canonical development bytes differ')
    rows = {part: read(bundle / 'datasets/base', part) for part in audit.DEV_NAMES}
    if any(len(rows[part]) != audit.DEV_COUNTS[part] for part in audit.DEV_NAMES):
        raise ValueError('Canonical development row counts differ')
    precision_path = precision / 'comparison.json'
    long_summary_path = verified_long / 'returned/summary.json'
    expected_refs = {'precision_audit': ('references/precision_audit.json', precision_path),
                     'long_context_summary': ('references/long_context_summary.json', long_summary_path)}
    if set(plan['completed_references']) != set(expected_refs):
        raise ValueError('Completed reference inventory differs')
    for key, (name, path) in expected_refs.items():
        if files[name] != path.read_bytes() or sha_bytes(files[name]) != plan['completed_references'][key]['sha256']:
            raise ValueError('Previously verified completed reference differs: ' + key)
    prior = parse(files['references/precision_audit.json'])
    long_verified = audit.load(verified_long / 'verification.json')
    if prior.get('status') != 'COMPLETED_BF16_AGGREGATES_MATCH_LOGS' or long_verified.get('sidecar_sha256') != long_import.SIDECAR_SHA:
        raise ValueError('Passed prior native verification is required')
    if long_verified['source_file_sha256']['summary.json'] != sha_bytes(files['references/long_context_summary.json']):
        raise ValueError('Verified long-context summary identity differs')
    baseline_spec = next(item for item in parent['runs'] if item['id'] == 'data_base_s42')
    expected_specs = {'base256': baseline_spec,
                      'long512': dict(baseline_spec, id='context_long512_base_s42', group='context', max_length=512)}
    old_base = prior['runs']['data_base_s42']
    old_long = audit.load(verified_long / 'returned/context_long512_base_s42/EXPORT_MANIFEST.json')
    if audit.sha(verified_long / 'returned/context_long512_base_s42/EXPORT_MANIFEST.json') != long_verified['source_file_sha256']['context_long512_base_s42/EXPORT_MANIFEST.json']:
        raise ValueError('Previously verified max512 export metadata changed')
    references = {'base256': old_base, 'long512': old_long}
    runs, model_reports = {}, {}
    manifest_path = bundle / 'datasets/base/manifest.json'
    for model_id in MODELS:
        record, native_ref = plan['models'][model_id], references[model_id]
        if record['spec'] != expected_specs[model_id] or record['source_sha256'] != native_ref['source_sha256'] or record['model_weights_sha256'] != native_ref['model_weights_sha256']:
            raise ValueError('Native model/spec/source fingerprint differs: ' + model_id)
        require_hash(record['model_weights_sha256'], 'reported model weights')
        fields = BASE_META if model_id == 'base256' else LONG_META
        if set(record['source_sha256']) != set(fields):
            raise ValueError('Native metadata inventory differs')
        raw = {}
        for name in fields:
            content = files['source_metadata/' + model_id + '/' + name]
            if sha_bytes(content) != record['source_sha256'][name]:
                raise ValueError('Returned native source metadata differs: ' + model_id + '/' + name)
            raw[name] = parse(content)
            if model_id == 'long512' and content != (verified_long / 'returned/context_long512_base_s42' / name).read_bytes():
                raise ValueError('Returned max512 metadata differs from verified original')
        model_reports[model_id] = verify_run(raw, expected_specs[model_id], audit.load(manifest_path), audit.sha(manifest_path), audit.FROZEN_SOURCES['train_transformer.py'])
        runs[model_id] = raw['run.json']
        if raw['training_resources.json']['training_precision'] != 'bf16' or raw['run.json']['seed'] != 42:
            raise ValueError('Native run precision or seed differs')
        if record['best_model_checkpoint'] != raw['training_summary.json']['best_model_checkpoint']:
            raise ValueError('Native checkpoint identity differs')
        if set(record['native_exports']) != set(MODES) or set(record['native_metrics']) != set(MODES):
            raise ValueError('Both native precision references are required')
        for mode in MODES:
            name = 'dev_scores_' + mode + '.json'
            old_path = (precision / 'data_base_s42' / name if model_id == 'base256'
                        else verified_long / 'returned/context_long512_base_s42' / name)
            native = files['native_references/' + model_id + '_' + mode + '.json']
            if native != old_path.read_bytes() or sha_bytes(native) != record['native_exports'][mode]['sha256'] or sha_bytes(native) != native_ref['output_sha256'][name]:
                raise ValueError('Native score bytes differ from verified references')
            assert_equal(native_ref[mode + '_metrics'], record['native_metrics'][mode], 'native metric reference/' + model_id + '/' + mode)
    return plan, rows, runs, model_reports


def metrics(payload, rows):
    _, logits = crossover.score_predictions(payload, rows)
    return development_metrics(logits['dev_en'] + logits['dev_silver'], rows['dev_en'] + rows['dev_silver'], audit.CLASSES)


def validate_resources(value):
    seconds = value.get('synchronized_wall_seconds')
    allocated, reserved = value.get('peak_allocated_bytes'), value.get('peak_reserved_bytes')
    if (type(seconds) not in [int, float] or not math.isfinite(seconds) or seconds <= 0
            or type(allocated) is not int or type(reserved) is not int or not 0 < allocated <= reserved
            or value.get('scope') != 'This inference cell, including tokenization; not training or a warmed latency benchmark.'):
        raise ValueError('Invalid inference resource measurement')


def verify_cells(files, plan, rows, runs):
    report = parse(files['outputs/report.json'])
    if (report.get('schema') != 'round3-context-crossover-result-v1' or report.get('status') != 'COMPLETED_NATIVE_REFERENCES_REPRODUCED'
            or report.get('sidecar_sha256') != SIDECAR_SHA or report.get('executed_helper_sha256') != HELPER_SHA
            or type(report.get('parameter_updates')) is not int or report['parameter_updates'] != 0
            or report.get('training_corpora_read') is not False or report.get('test_partitions_read') is not False
            or report.get('native_bf16_acceleration_claimed') is not False):
        raise ValueError('Expected completed, native-reproduced inference-only crossover')
    replication_environment = parse((ROOT / 'data/round3_replication_tools/ROUND3_REPLICATION_PLAN.json').read_bytes())['environment']
    assert_equal(replication_environment, plan['environment'], 'passed environment reference')
    # This pure checker compares recorded fields and never initializes CUDA.
    import replicate_round3 as seed
    seed.verify_environment(report['environment'], plan['environment'])
    expected_native = {crossover.cell_id(model, runs[model]['max_length'], mode) for model in MODELS for mode in MODES}
    if set(report.get('cells', {})) != cell_names() or set(report.get('output_sha256', {})) != {name + '.json' for name in cell_names()} or set(report.get('native_checks', {})) != expected_native:
        raise ValueError('All eight cells and four native checks are required')
    verified, counts_by_cap = {}, {}
    for model in MODELS:
        record, saved_run = plan['models'][model], runs[model]
        for cap in [256, 512]:
            for mode in MODES:
                name = crossover.cell_id(model, cap, mode)
                data = files['outputs/' + name + '.json']
                if sha_bytes(data) != report['output_sha256'][name + '.json']:
                    raise ValueError('Crossover output checksum differs')
                score, cell = parse(data), report['cells'][name]
                expected = crossover.build_score(model, record, saved_run, cap, mode, score.get('partitions'))
                if set(score) != set(expected):
                    raise ValueError('Only compact score/provenance fields are accepted')
                for key in expected:
                    if key != 'partitions':
                        assert_equal(expected[key], score[key], 'score provenance/' + key)
                computed = metrics(score, rows)
                if (set(computed) != set(METRICS) or cell.get('model_id') != model or cell.get('training_max_length') != saved_run['max_length']
                        or cell.get('evaluation_max_length') != cap or cell.get('precision') != mode):
                    raise ValueError('Cell training/evaluation cap or precision differs')
                crossover.require_metrics(computed, cell['metrics'])
                count = cell.get('token_counts', {})
                if set(count) != set(audit.DEV_NAMES):
                    raise ValueError('Both canonical development token counts are required')
                for part in audit.DEV_NAMES:
                    value, number = count[part], len(rows[part])
                    if (set(value) != {'rows', 'truncated', 'windows'} or type(value['rows']) is not int or type(value['windows']) is not int
                            or value['rows'] != number or value['windows'] != number
                            or type(value['truncated']) is not int or not 0 <= value['truncated'] <= number):
                        raise ValueError('Invalid reported development token counts')
                if cap in counts_by_cap and count != counts_by_cap[cap]:
                    raise ValueError('Token counts must agree at the same cap across models and modes')
                counts_by_cap[cap] = count
                validate_resources(cell['resources'])
                native = cap == saved_run['max_length']
                if native:
                    expected_score = parse(files['native_references/' + model + '_' + mode + '.json'])
                    expected_metrics = metrics(expected_score, rows)
                    crossover.require_metrics(expected_metrics, record['native_metrics'][mode])
                    checked = crossover.native_comparison(score, expected_score, computed, expected_metrics, rows)
                    assert_equal(checked, report['native_checks'][name], 'native prediction/metric reproduction')
                    if not checked['passed']:
                        raise ValueError('Native predictions must reproduce before crossed-cap interpretation')
                verified[name] = dict(model_id=model, training_max_length=saved_run['max_length'], evaluation_max_length=cap,
                                      precision=mode, native=native, metrics=computed, token_counts=count, resources=cell['resources'])
    for model in MODELS:
        cap = runs[model]['max_length']
        if sum(row['truncated'] for row in counts_by_cap[cap].values()) != runs[model]['dev_truncated']:
            raise ValueError('Native token-count totals differ from saved run metadata')
    if set(report.get('tokenizer_sha256', {})) != set(MODELS):
        raise ValueError('Both reported tokenizer fingerprints are required')
    for values in report['tokenizer_sha256'].values():
        if set(values) != {'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'}:
            raise ValueError('Unexpected reported tokenizer asset inventory')
        for digest in values.values():
            require_hash(digest, 'reported tokenizer asset')
    if report['tokenizer_sha256']['base256'] != report['tokenizer_sha256']['long512']:
        raise ValueError('The crossover expects identical recorded tokenizer assets')
    return report, verified


def contrasts(cells):
    within, between = {}, {}
    for mode in MODES:
        within[mode], between[mode] = {}, {}
        for model, native in [('base256', 256), ('long512', 512)]:
            other = 512 if native == 256 else 256
            before, after = [cells[crossover.cell_id(model, cap, mode)]['metrics'] for cap in [native, other]]
            within[mode][model] = {metric: after[metric] - before[metric] for metric in METRICS}
        for cap in [256, 512]:
            base, long = [cells[crossover.cell_id(model, cap, mode)]['metrics'] for model in MODELS]
            between[mode][str(cap)] = {metric: long[metric] - base[metric] for metric in METRICS}
    return dict(within_model_crossed_minus_native=within, between_models_long_minus_base_at_fixed_cap=between,
                scope='Descriptive differences for two fitted models on reused development; not causal effects or independent confirmation')


def verify_returned(source, bundle, tools, precision, verified_long):
    files = returned_files(source)
    plan, rows, runs, model_reports = verify_trust(files, bundle, tools, precision, verified_long)
    execution, cells = verify_cells(files, plan, rows, runs)
    report = dict(schema='round3-context-crossover-verification-v1', status='All eight development cells and four native prediction checks verified',
                  source_inventory_files=len(files), source_file_sha256={name: sha_bytes(data) for name, data in files.items()},
                  importer_script_sha256=audit.sha(pathlib.Path(__file__)), sidecar_sha256=SIDECAR_SHA,
                  delivered_and_recorded_executed_helper_sha256=HELPER_SHA, training_runner_sha256=audit.FROZEN_SOURCES['train_transformer.py'],
                  parameter_updates=0, cells=cells, native_checks=execution['native_checks'], contrasts=contrasts(cells),
                  metric_values_recomputed=sum(len(cell['metrics']) for cell in cells.values()),
                  native_class_comparisons=len(execution['native_checks']) * sum(map(len, rows.values())),
                  total_cell_predictions=len(cells) * sum(map(len, rows.values())),
                  native_source_models=model_reports, environment_recorded=execution['environment'],
                  reported_tokenizer_sha256=execution['tokenizer_sha256'], model_weights_locally_verified=False,
                  training_corpora_read=False, test_partitions_read=False, model_weights_read=False, cuda_initialized=False,
                  archive_verification='Extracted JSON/log directory only; no returned result ZIP supplied or verified', limitations=LIMITS)
    return report, files


def review_text(report):
    lines = ['ROUND 3 — VERIFIED INFERENCE-ONLY CONTEXT CROSSOVER', '',
             'All 29 extracted records archived byte-for-byte; actual returned ZIP not independently verified.',
             'All eight model/cap/precision cells (144 metrics; 12,856 predictions) recomputed.',
             'Four native class/metric checks pass: 6,428 class comparisons against the saved forward exports.',
             'Zero parameter updates are recorded; no training, test evaluation, GPU inference or weight loading occurred in this importer.', '']
    for mode in ['bf16', 'fp32']:
        lines += [mode.upper() + ' pooled development macro-F1:', '                        Evaluate256  Evaluate512']
        for model, label in [('base256', 'Trained256'), ('long512', 'Trained512')]:
            values = [report['cells'][crossover.cell_id(model, cap, mode)]['metrics']['macro_f1'] for cap in [256, 512]]
            lines.append('%-24s%.6f     %.6f' % (label, *values))
        lines.append('')
        for model in MODELS:
            for cap in [256, 512]:
                cell = report['cells'][crossover.cell_id(model, cap, mode)]; m = cell['metrics']
                lines.append('%s -> %s: EN F1 %.6f; silver KK F1 %.6f; pooled misses/false alarms %d/%d; silver KK misses/false alarms %d/%d.' %
                             (model, cap, m['en_macro_f1'], m['kk_macro_f1'], m['attack_misses'], m['legitimate_false_alarms'], m['kk_attack_misses'], m['kk_legitimate_false_alarms']))
        lines.append('')
    lines += ['INTERPRETATION',
              'Both fitted checkpoints have higher pooled three-class F1 at their native evaluation cap. The 256-trained/256-evaluated cell remains highest in this selected development comparison.',
              'At evaluation cap512, the 512-trained model has higher pooled/English three-class F1, while the 256-trained model has higher silver-Kazakh three-class F1. The results do not support saying that256 training is universally better.',
              'Keep the original contents-only256 context reference and close these context screens. Crossed-cap results are sensitivity diagnostics, not new validated configurations or causal explanations.',
              'Further training should be guided by reviewed labels/translations and a fresh evaluation; those human-data tasks remain pending.', '', 'LIMITATIONS']
    return '\n'.join(lines + ['- ' + line for line in LIMITS]) + '\n'


def import_returned(source, bundle, tools, precision, verified_long, out):
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError('Choose a fresh versioned crossover verification directory')
    if any(out.resolve().is_relative_to(pathlib.Path(path).resolve()) for path in [source, bundle, tools, precision, verified_long]):
        raise ValueError('Output must be outside frozen/source directories')
    report, files = verify_returned(source, bundle, tools, precision, verified_long)
    out.mkdir(parents=True)
    for name, data in files.items():
        destination = out / 'returned' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    audit.write(out / 'verification.json', report)
    values = []
    for name, cell in report['cells'].items():
        for prefix, language in [('', 'pooled'), ('en_', 'English'), ('kk_', 'silver_Kazakh')]:
            values.append(dict(cell=name, model_id=cell['model_id'], training_max_length=cell['training_max_length'], evaluation_max_length=cell['evaluation_max_length'],
                               precision=cell['precision'], native=cell['native'], language=language,
                               **{metric: cell['metrics'][prefix + metric] for metric in audit.METRIC_NAMES}))
    with (out / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    (out / 'RESULT_REVIEW.txt').write_text(review_text(report))
    print('Verified all eight cells and four native checks; saved:', out)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=pathlib.Path)
    p.add_argument('--bundle', type=pathlib.Path, default=ROOT / 'data/round3_gpu_bundle')
    p.add_argument('--tools', type=pathlib.Path, default=ROOT / 'data/round3_context_crossover_tools')
    p.add_argument('--precision', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/precision_verified/returned')
    p.add_argument('--verified-long', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/long_context_verified')
    p.add_argument('--out', type=pathlib.Path, default=ROOT / 'data/experiments/round3_2026-11-30/context_crossover_verified')
    a = p.parse_args(argv)
    import_returned(a.source, a.bundle, a.tools, a.precision, a.verified_long, a.out)


if __name__ == '__main__':
    main()
