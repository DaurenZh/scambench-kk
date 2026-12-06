"""Development-only context crossover using two saved checkpoints; no training."""
import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import pathlib
import sys
import tempfile
import time
import traceback
import zipfile

PLAN_NAME = 'ROUND3_CONTEXT_CROSSOVER_PLAN.json'
TOOLS_CHECKS = 'round3_context_crossover_tools_checksums.json'
OUTPUT_DIR = 'round3_context_crossover_outputs'
HELPER_SHA = '5ccca2c72d21787efd3c97d95c3e40a97dc2828c82ae88b39fa7286de5f0ae4b'
DEV_NAMES = ['dev_en', 'dev_silver']
MODEL_IDS = ['base256', 'long512']
PRECISIONS = ['fp32', 'bf16']
METADATA_NAMES = {'run.json', 'training_summary.json', 'training_resources.json',
                  'validation_metrics.json', 'training_log.json', 'config.json'}


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    pathlib.Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def reference_helper(root):
    path = pathlib.Path(root) / 'replicate_round3.py'
    if sha(path) != HELPER_SHA:
        raise ValueError('Keep the verified notebook18 helper unchanged')
    spec = importlib.util.spec_from_file_location('_context_crossover_reference', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_stage(root, check_environment=True, require_weights=True):
    """Verify only metadata, frozen source, dev data and optional model weights."""
    root = pathlib.Path(root).resolve()
    plan = load(root / PLAN_NAME)
    checks = load(root / TOOLS_CHECKS)
    for name in [PLAN_NAME, 'round3_context_crossover.py']:
        if checks.get(name) != sha(root / name):
            raise ValueError('Crossover sidecar/helper differs')
    if plan.get('schema') != 'round3-context-crossover-v1' or list(plan.get('models', {})) != MODEL_IDS:
        raise ValueError('Unexpected two-checkpoint crossover plan')
    helper = reference_helper(root)
    for name, digest in plan['source_sha256'].items():
        allowed = {'plan.json', 'checksums.json', *helper.FROZEN_SOURCES,
                   'replicate_round3.py', 'ROUND3_REPLICATION_PLAN.json',
                   'round3_replication_tools_checksums.json', 'ROUND3_LONG_CONTEXT_PLAN.json',
                   'round3_long_context.py', 'round3_long_context_tools_checksums.json'}
        if name not in allowed or sha(root / name) != digest:
            raise ValueError('Pinned source/sidecar differs: ' + name)
    if sha(root / 'plan.json') != helper.FROZEN_PLAN_SHA or sha(root / 'checksums.json') != helper.FROZEN_CHECKSUMS_SHA:
        raise ValueError('Original frozen parent differs')
    parent = load(root / 'plan.json')
    baseline = next(item for item in parent['runs'] if item['id'] == 'data_base_s42')
    expected_specs = {
        'base256': baseline,
        'long512': dict(baseline, id='context_long512_base_s42', group='context', max_length=512),
    }
    for name, digest in plan['development_sha256'].items():
        if name not in {'datasets/base/manifest.json', 'datasets/base/dev_en.jsonl', 'datasets/base/dev_silver.jsonl'}:
            raise ValueError('Only canonical development files may be opened')
        if sha(root / name) != digest:
            raise ValueError('Canonical development bytes differ: ' + name)
    rows = helper.dev_rows(root, baseline)
    records = {}
    for model_id, record in plan['models'].items():
        if record['spec'] != expected_specs[model_id]:
            raise ValueError('Checkpoint settings differ from the registered native context')
        if set(record.get('native_exports', {})) != set(PRECISIONS) or set(record.get('native_metrics', {})) != set(PRECISIONS):
            raise ValueError('Both native numerical references are required')
        folder = root / 'round3_results' / record['spec']['id']
        for name, digest in record['source_sha256'].items():
            if name not in METADATA_NAMES or sha(folder / name) != digest:
                raise ValueError('Saved checkpoint metadata differs: ' + name)
        run, summary, resource = helper.verify_run(root, record['spec'])
        if run['input_format'] != 'contents' or run['context_policy'] != 'head_tail':
            raise ValueError('Both checkpoints must retain original contents/head+tail policy')
        if require_weights and sha(helper.weight_path(folder)) != record['model_weights_sha256']:
            raise ValueError('Selected checkpoint weights differ')
        for precision, native in record['native_exports'].items():
            if precision not in PRECISIONS or sha(root / native['relative_path']) != native['sha256']:
                raise ValueError('Native development reference differs')
            payload = load(root / native['relative_path'])
            score_predictions(payload, rows)
            if (payload.get('model_weights_sha256') != record['model_weights_sha256']
                    or payload.get('best_model_checkpoint') != summary['best_model_checkpoint']
                    or payload.get('manifest_sha256') != run['manifest_sha256']
                    or payload.get('input_format') != 'contents' or payload.get('context_policy') != 'head_tail'):
                raise ValueError('Native reference checkpoint/input identity differs')
            computed = helper.metric_values(payload['partitions'], rows)
            require_metrics(computed, record['native_metrics'][precision])
        records[model_id] = dict(run=run, summary=summary, resource=resource)
    for key, record in plan['completed_references'].items():
        if sha(root / record['relative_path']) != record['sha256']:
            raise ValueError('Completed evidence differs: ' + key)
    if check_environment:
        helper.verify_environment(helper.runtime_environment(), plan['environment'])
    return plan, helper, rows, records


def require_metrics(computed, expected):
    if set(computed) != set(expected) or any(
            type(expected[key]) not in [int, float] or not math.isfinite(expected[key])
            or abs(value - expected[key]) > 1e-10 for key, value in computed.items()):
        raise ValueError('All 18 development metrics must reproduce')


def score_predictions(payload, rows):
    if (payload.get('classes') != ['LEGITIMATE', 'SUSPICIOUS', 'SCAM']
            or payload.get('partition_selection') != 'dev_only'
            or set(payload.get('partitions', {})) != set(DEV_NAMES)):
        raise ValueError('Only fixed-class canonical development scores are accepted')
    predicted, aligned = {}, {}
    for name in DEV_NAMES:
        values = payload['partitions'][name]
        if not isinstance(values, list):
            raise ValueError('Invalid development score records')
        index = {item.get('id'): item for item in values}
        if len(index) != len(values) or set(index) != {row['id'] for row in rows[name]}:
            raise ValueError('Development IDs differ or repeat')
        predicted[name], aligned[name] = [], []
        for row in rows[name]:
            item = index[row['id']]
            logits = item.get('logits')
            if (set(item) != {'id', 'family', 'label', 'logits'}
                    or item.get('family') != row['family'] or type(item.get('label')) is not int
                    or item['label'] != row['label'] or not isinstance(logits, list) or len(logits) != 3
                    or any(type(value) not in [int, float] or not math.isfinite(value) for value in logits)):
                raise ValueError('Invalid development family, label or finite logits')
            predicted[name].append(max(range(3), key=lambda i: logits[i]))
            aligned[name].append(logits)
    return predicted, aligned


def effective_run(saved, evaluation_length):
    if evaluation_length not in [256, 512] or saved.get('max_length') not in [256, 512]:
        raise ValueError('Only the two explicit context caps are allowed')
    if saved.get('input_format') != 'contents' or saved.get('context_policy') != 'head_tail':
        raise ValueError('Role formatting and context policy stay unchanged')
    return dict(saved, max_length=evaluation_length)


def native_comparison(actual, expected, metrics, expected_metrics, rows):
    actual_predictions, actual_logits = score_predictions(actual, rows)
    expected_predictions, expected_logits = score_predictions(expected, rows)
    mismatch = sum(a != b for part in DEV_NAMES for a, b in zip(actual_predictions[part], expected_predictions[part]))
    metric_differences = {key: metrics[key] - expected_metrics[key] for key in metrics}
    max_logit_delta = max(abs(a - b) for part in DEV_NAMES
                          for av, bv in zip(actual_logits[part], expected_logits[part])
                          for a, b in zip(av, bv))
    return dict(passed=mismatch == 0 and all(abs(value) <= 1e-10 for value in metric_differences.values()),
                class_prediction_mismatches=mismatch, metric_differences=metric_differences,
                max_absolute_logit_difference=max_logit_delta,
                logit_scope='Diagnostic numerical difference only; bitwise logits are not required.')


class CudaBackend:
    """One checkpoint resident at a time; all model calls use inference mode."""
    def __init__(self, root):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
        root = pathlib.Path(root).resolve()
        sys.path.insert(0, str(root))
        for name in ['train_transformer', 'export_xlmr_scores']:
            existing = sys.modules.get(name)
            if existing is not None and pathlib.Path(existing.__file__).resolve() != root / (name + '.py'):
                raise ValueError('Use the provided fresh child; an unfrozen input module is already imported')
        self.exporter = importlib.import_module('export_xlmr_scores')
        self.torch = torch
        self.model_class, self.tokenizer_class, self.collator_class = AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
        self.model = self.tokenizer = self.collator = None

    def load(self, folder):
        if self.model is not None:
            raise ValueError('Only one model may be loaded on the GPU')
        self.tokenizer = self.tokenizer_class.from_pretrained(folder, local_files_only=True)
        self.collator = self.collator_class(self.tokenizer, pad_to_multiple_of=8)
        self.model = self.model_class.from_pretrained(folder, local_files_only=True,
                                                    torch_dtype=self.torch.float32).float().to('cuda').eval()
        if any(parameter.dtype != self.torch.float32 for parameter in self.model.parameters()):
            raise ValueError('Inference weights must remain FP32 in both numerical modes')
        names = ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'sentencepiece.bpe.model']
        return {name: sha(pathlib.Path(folder) / name) for name in names if (pathlib.Path(folder) / name).is_file()}

    def infer(self, rows, run, evaluation_length, precision):
        if self.model is None or precision not in PRECISIONS:
            raise ValueError('Load one verified model and select an explicit numerical mode')
        applied = effective_run(run, evaluation_length)
        torch = self.torch
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start = time.perf_counter()
        parts, token_counts = {}, {}
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            for name in DEV_NAMES:
                encoded = self.exporter.EncodedRows(rows[name], self.tokenizer, evaluation_length,
                                                   input_format='contents', context_policy='head_tail', window_overlap=64)
                token_counts[name] = dict(rows=len(rows[name]), truncated=encoded.truncated, windows=len(encoded))
                del encoded
                logits = self.exporter.infer_logits(rows[name], self.tokenizer, self.model, applied, 'cuda',
                                                    collator=self.collator, torch_module=torch)
                parts[name] = [dict(id=row['id'], family=row['family'], label=row['label'], logits=value)
                               for row, value in zip(rows[name], logits)]
        torch.cuda.synchronize()
        resource = dict(synchronized_wall_seconds=time.perf_counter() - start,
                        peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
                        peak_reserved_bytes=int(torch.cuda.max_memory_reserved()),
                        scope='This inference cell, including tokenization; not training or a warmed latency benchmark.')
        return parts, token_counts, resource

    def release(self):
        self.model = self.tokenizer = self.collator = None
        gc.collect()
        self.torch.cuda.empty_cache(); self.torch.cuda.synchronize()


def cell_id(model_id, evaluation_length, precision):
    return model_id + '_eval' + str(evaluation_length) + '_' + precision


def build_score(model_id, record, run, evaluation_length, precision, parts):
    effective_run(run, evaluation_length)
    return dict(schema='round3-context-crossover-scores-v1', model_id=model_id,
                training_max_length=run['max_length'], evaluation_max_length=evaluation_length,
                effective_policy_override=dict(max_length=dict(saved=run['max_length'], applied=evaluation_length)),
                classes=['LEGITIMATE', 'SUSPICIOUS', 'SCAM'], partition_selection='dev_only',
                model_weights_sha256=record['model_weights_sha256'], manifest_sha256=run['manifest_sha256'],
                best_model_checkpoint=record['best_model_checkpoint'],
                source_run_sha256=record['source_sha256']['run.json'], input_format='contents', context_policy='head_tail',
                window_overlap=64, window_aggregation='mean logits per conversation',
                precision_provenance=dict(weights_dtype='float32', forward=precision,
                                          bf16_autocast_enabled=precision == 'bf16', native_bf16=False), partitions=parts)


def infer_in_process(root, backend=None):
    root = pathlib.Path(root).resolve()
    plan, helper, rows, records = verify_stage(root)
    out = root / OUTPUT_DIR
    out.mkdir(exist_ok=True)
    if any(path.name != 'console.log' for path in out.iterdir()):
        raise ValueError('Existing crossover evidence is preserved; choose a fresh stage/version')
    backend = CudaBackend(root) if backend is None else backend
    report = dict(schema='round3-context-crossover-result-v1', sidecar_sha256=sha(root / PLAN_NAME),
                  executed_helper_sha256=sha(root / 'round3_context_crossover.py'), status='RUNNING',
                  environment=helper.runtime_environment(), cells={}, output_sha256={}, native_checks={},
                  interpretation='Post-development-selected, single-seed input-budget sensitivity; no new training, independent test, causal architecture claim or policy promotion.',
                  training_corpora_read=False, test_partitions_read=False, parameter_updates=0,
                  native_bf16_acceleration_claimed=False)
    write(out / 'report.json', report)

    def compute(model_id, evaluation_length, precision):
        record, run = plan['models'][model_id], records[model_id]['run']
        parts, counts, resource = backend.infer(rows, run, evaluation_length, precision)
        score = build_score(model_id, record, run, evaluation_length, precision, parts)
        score_predictions(score, rows)
        metrics = helper.metric_values(parts, rows)
        name = cell_id(model_id, evaluation_length, precision)
        path = out / (name + '.json')
        if path.exists():
            raise ValueError('Existing cell evidence is preserved')
        write(path, score)
        report['output_sha256'][path.name] = sha(path)
        report['cells'][name] = dict(model_id=model_id, training_max_length=run['max_length'],
                                   evaluation_max_length=evaluation_length, precision=precision,
                                   metrics=metrics, token_counts=counts, resources=resource)
        return score, metrics

    try:
        # Both native checkpoints must reproduce before any changed-cap inference.
        for model_id in MODEL_IDS:
            record, run = plan['models'][model_id], records[model_id]['run']
            assets = backend.load(root / 'round3_results' / record['spec']['id'])
            try:
                for precision in PRECISIONS:
                    score, metrics = compute(model_id, run['max_length'], precision)
                    reference = load(root / record['native_exports'][precision]['relative_path'])
                    checked = native_comparison(score, reference, metrics, record['native_metrics'][precision], rows)
                    report['native_checks'][cell_id(model_id, run['max_length'], precision)] = checked
                    if not checked['passed']:
                        report['status'] = 'NATIVE_REPRODUCTION_MISMATCH'
                        write(out / 'report.json', report)
                        print('Native mismatch retained; all changed-cap comparisons skipped.')
                        return report
                report.setdefault('tokenizer_sha256', {})[model_id] = assets
            finally:
                backend.release()
        for model_id in MODEL_IDS:
            record, run = plan['models'][model_id], records[model_id]['run']
            backend.load(root / 'round3_results' / record['spec']['id'])
            try:
                changed_cap = 512 if run['max_length'] == 256 else 256
                for precision in PRECISIONS:
                    compute(model_id, changed_cap, precision)
            finally:
                backend.release()
        report['status'] = 'COMPLETED_NATIVE_REFERENCES_REPRODUCED'
    except BaseException as error:
        report.update(status='INTERRUPTED' if isinstance(error, KeyboardInterrupt) else 'FAILED',
                      exception_type=type(error).__name__, error_message=str(error)[:2000],
                      scope='Partial inference evidence retained; no checkpoint or setting was changed.')
        traceback.print_exc()
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        write(out / 'report.json', report)
    return report


def verify_outputs(root):
    root = pathlib.Path(root).resolve()
    plan, helper, rows, records = verify_stage(root, check_environment=False, require_weights=False)
    out = root / OUTPUT_DIR
    report = load(out / 'report.json')
    if (report.get('schema') != 'round3-context-crossover-result-v1'
            or report.get('sidecar_sha256') != sha(root / PLAN_NAME)
            or report.get('executed_helper_sha256') != sha(root / 'round3_context_crossover.py')
            or report.get('parameter_updates') != 0):
        raise ValueError('Crossover result identity differs')
    for filename, digest in report['output_sha256'].items():
        if filename not in {cell_id(model, cap, mode) + '.json' for model in MODEL_IDS for cap in [256, 512] for mode in PRECISIONS}:
            raise ValueError('Unexpected crossover output')
        if sha(out / filename) != digest:
            raise ValueError('Crossover score fingerprint differs')
        score = load(out / filename)
        score_predictions(score, rows)
        name = filename.removesuffix('.json')
        cell = report['cells'][name]
        run = records[cell['model_id']]['run']
        record = plan['models'][cell['model_id']]
        provenance = score.get('precision_provenance', {})
        if (score.get('training_max_length') != run['max_length']
                or score.get('evaluation_max_length') != cell['evaluation_max_length']
                or name != cell_id(cell['model_id'], cell['evaluation_max_length'], cell['precision'])
                or score.get('model_id') != cell['model_id']
                or score.get('model_weights_sha256') != record['model_weights_sha256']
                or score.get('source_run_sha256') != record['source_sha256']['run.json']
                or score.get('best_model_checkpoint') != record['best_model_checkpoint']
                or score.get('manifest_sha256') != run['manifest_sha256']
                or score.get('effective_policy_override') != dict(max_length=dict(saved=run['max_length'], applied=cell['evaluation_max_length']))
                or score.get('input_format') != 'contents' or score.get('context_policy') != 'head_tail'
                or score.get('window_overlap') != 64 or score.get('window_aggregation') != 'mean logits per conversation'
                or provenance.get('weights_dtype') != 'float32' or provenance.get('forward') != cell['precision']
                or provenance.get('bf16_autocast_enabled') is not (cell['precision'] == 'bf16')
                or provenance.get('native_bf16') is not False):
            raise ValueError('Training/evaluation context provenance differs')
        require_metrics(helper.metric_values(score['partitions'], rows), cell['metrics'])
        if cell['evaluation_max_length'] == run['max_length']:
            checked = native_comparison(score, load(root / record['native_exports'][cell['precision']]['relative_path']),
                                        cell['metrics'], record['native_metrics'][cell['precision']], rows)
            if checked != report['native_checks'].get(name):
                raise ValueError('Native reproduction status differs from saved predictions')
    if report['status'] == 'COMPLETED_NATIVE_REFERENCES_REPRODUCED':
        if len(report['output_sha256']) != 8 or len(report['native_checks']) != 4 or not all(item['passed'] for item in report['native_checks'].values()):
            raise ValueError('Complete crossover requires eight cells and four passed native checks')
    return report


def run_inference(root, launcher=None):
    root = pathlib.Path(root).resolve()
    plan, helper, _, _ = verify_stage(root)
    out = root / OUTPUT_DIR
    if out.exists():
        if (out / 'report.json').is_file():
            report = verify_outputs(root)
            print('Existing crossover results retained:', report['status'])
            return report
        raise ValueError('Existing incomplete output retained; inspect its console.log and package evidence')
    if launcher is None:
        launcher = helper.frozen_launcher(root)
    try:
        launcher('round3_context_crossover.py', 'infer-child', '--bundle', str(root), '--output', OUTPUT_DIR, cwd=root)
    except BaseException:
        if not (out / 'report.json').is_file():
            print('Child stopped before its report; existing console.log is retained for packaging.')
        raise
    report = verify_outputs(root)
    print('Crossover status:', report['status'])
    return report


def export_results(root):
    root = pathlib.Path(root).resolve()
    plan, _, _, _ = verify_stage(root, check_environment=False, require_weights=False)
    out = root / OUTPUT_DIR
    if (out / 'report.json').is_file():
        verify_outputs(root)
    sources = [(root / PLAN_NAME, PLAN_NAME), (root / 'plan.json', 'parent_plan.json')]
    for model_id, record in plan['models'].items():
        for precision, native in record['native_exports'].items():
            sources.append((root / native['relative_path'], 'native_references/' + model_id + '_' + precision + '.json'))
        for name in record['source_sha256']:
            sources.append((root / 'round3_results' / record['spec']['id'] / name, 'source_metadata/' + model_id + '/' + name))
    for key, record in plan['completed_references'].items():
        sources.append((root / record['relative_path'], 'references/' + key + '.json'))
    if out.exists():
        allowed = {'report.json', 'console.log'} | {cell_id(model, cap, mode) + '.json' for model in MODEL_IDS for cap in [256, 512] for mode in PRECISIONS}
        for path in out.iterdir():
            if path.is_symlink() or not path.is_file() or path.name not in allowed:
                raise ValueError('Only compact development scores/status/logs may be returned')
            sources.append((path, 'outputs/' + path.name))
    destination = root / 'round3_context_crossover_results.zip'
    if destination.exists():
        raise ValueError('Existing return ZIP preserved; use a new version instead of overwriting it')
    descriptor, filename = tempfile.mkstemp(prefix='.context-crossover-', suffix='.partial', dir=str(root))
    os.close(descriptor)
    temporary = pathlib.Path(filename)
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path, name in sources:
                archive.write(path, name)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print('Return:', destination, '(development inference only; no weights/raw conversation text)')
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['verify', 'run', 'infer-child', 'export'])
    parser.add_argument('--bundle', type=pathlib.Path, default=pathlib.Path.cwd())
    parser.add_argument('--output', help='Frozen launcher log directory; must be the unique stage output')
    args = parser.parse_args(argv)
    if args.output is not None and args.output != OUTPUT_DIR:
        raise ValueError('Use the unique stage output directory')
    if args.command == 'verify':
        verify_stage(args.bundle); print('Development sources and both saved models verified; no training requested.')
    elif args.command == 'run':
        run_inference(args.bundle)
    elif args.command == 'infer-child':
        print(json.dumps(infer_in_process(args.bundle), indent=2))
    else:
        export_results(args.bundle)


if __name__ == '__main__':
    main()
