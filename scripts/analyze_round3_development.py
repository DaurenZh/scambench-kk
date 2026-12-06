"""Paired, family-cluster analysis of the four fixed-budget development exports.

Only dev_en/dev_silver rows are read. Exported FP32 scores are distinguished from
Trainer mixed-precision checkpoint-selection metrics. No model is trained here.
"""
import argparse
import csv
import hashlib
import json
import math
import pathlib
import re

import numpy as np
from import_round3_results import verify_run
from train_transformer import CLASSES, read

ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS = ['data_base_s42', 'data_en_plus_s42', 'data_kk_plus_s42', 'data_both_s42']
VARIANTS = ['base', 'en_plus', 'kk_plus', 'both']
VARIANT_DESCRIPTIONS = {
    'base': 'Original bilingual clean training pool',
    'en_plus': 'Bilingual base plus 651 English additions',
    'kk_plus': 'Bilingual base plus 651 silver Kazakh additions',
    'both': 'Bilingual base plus both sets of 651 additions',
}
DEV_PARTITIONS = ['dev_en', 'dev_silver']
VIEWS = ['pooled', 'en', 'silver_kk']
REVISION = 'e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'
# Six pairwise comparisons and a difference-of-differences interaction. Positive
# delta means higher F1 for the named left-hand configuration/contrast.
CONTRASTS = {
    'en_plus_minus_base': [-1, 1, 0, 0],
    'kk_plus_minus_base': [-1, 0, 1, 0],
    'both_minus_base': [-1, 0, 0, 1],
    'both_minus_en_plus': [0, -1, 0, 1],
    'both_minus_kk_plus': [0, 0, -1, 1],
    'en_plus_minus_kk_plus': [0, 1, -1, 0],
    'interaction': [1, -1, -1, 1],
}
RUN_RECORDS = ['run.json', 'training_summary.json', 'training_log.json',
               'validation_metrics.json', 'training_resources.json']


def sha_bytes(value): return hashlib.sha256(value).hexdigest()
def sha(path): return sha_bytes(pathlib.Path(path).read_bytes())
def load(path): return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def checked_bytes(bundle, relative, checks):
    path = pathlib.Path(bundle) / relative
    data = path.read_bytes()
    if checks.get(relative) != sha_bytes(data):
        raise ValueError('Frozen bundle fingerprint differs: ' + relative)
    return data


def validate_score_export(payload, rows, run, summary):
    if (payload.get('classes') != CLASSES or payload.get('manifest_sha256') != run['manifest_sha256']
            or payload.get('best_model_checkpoint') != summary['best_model_checkpoint']
            or not isinstance(payload.get('model_weights_sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', payload['model_weights_sha256']) is None):
        raise ValueError('Score export model/data/checkpoint/class identity differs')
    if payload.get('partition_selection') != 'dev_only' or set(payload.get('partitions', {})) != set(DEV_PARTITIONS):
        raise ValueError('Require development-only scores; held-out partitions are not accepted')
    for key, default in [('input_format', 'contents'), ('context_policy', 'head_tail'), ('window_overlap', 64)]:
        if payload.get(key, default) != run.get(key, default):
            raise ValueError('Score export preprocessing differs: ' + key)
    if payload.get('window_aggregation') != 'mean logits per conversation':
        raise ValueError('Unexpected score aggregation policy')
    predictions = {}
    for name in DEV_PARTITIONS:
        canonical = rows[name]; returned = payload['partitions'][name]
        if not isinstance(returned, list) or any(not isinstance(r, dict) for r in returned):
            raise ValueError('Malformed development score rows')
        index = {r.get('id'): r for r in returned}
        if len(index) != len(returned) or set(index) != {r['id'] for r in canonical}:
            raise ValueError('Development IDs differ or repeat')
        ordered = []
        for row in canonical:
            item = index[row['id']]; logits = item.get('logits')
            if (item.get('family') != row['family'] or type(item.get('label')) is not int
                    or item['label'] != row['label']):
                raise ValueError('Development family/label differs from canonical rows')
            if (not isinstance(logits, list) or len(logits) != 3
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in logits)):
                raise ValueError('Expected three finite numeric logits per development row')
            ordered.append(int(np.argmax(logits)))
        predictions[name] = np.asarray(ordered, dtype=int)
    return predictions


def family_confusion_counts(truth, predictions, families):
    """One confusion-count tensor per family and fitted model; shared languages stay together."""
    truth = np.asarray(truth); predictions = np.asarray(predictions)
    if (truth.ndim != 1 or predictions.ndim != 2 or predictions.shape[1] != len(truth)
            or len(families) != len(truth) or len(truth) == 0
            or not np.issubdtype(truth.dtype, np.integer) or not np.issubdtype(predictions.dtype, np.integer)
            or np.any(truth < 0) or np.any(truth > 2) or np.any(predictions < 0) or np.any(predictions > 2)
            or any(not isinstance(family, str) or not family for family in families)):
        raise ValueError('Invalid labels, predictions or family mapping')
    names = sorted(set(families)); index = {family: i for i, family in enumerate(names)}
    indices = np.asarray([index[family] for family in families], dtype=int)
    counts = np.zeros((len(names), predictions.shape[0], 3, 3), dtype=np.int64)
    for model, labels in enumerate(predictions):
        np.add.at(counts[:, model], (indices, truth, labels), 1)
    return names, counts


def macro_f1(confusion):
    """Macro-F1 over the fixed matrix classes, including zero for undefined classes."""
    confusion = np.asarray(confusion, dtype=float)
    tp = np.diagonal(confusion, axis1=-2, axis2=-1)
    denominator = confusion.sum(axis=-1) + confusion.sum(axis=-2)
    values = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0)
    return values.mean(axis=-1)


def binary_confusion(confusion):
    confusion = np.asarray(confusion)
    result = np.empty((*confusion.shape[:-2], 2, 2), dtype=confusion.dtype)
    result[..., 0, 0] = confusion[..., 0, 0]
    result[..., 0, 1] = confusion[..., 0, 1:].sum(axis=-1)
    result[..., 1, 0] = confusion[..., 1:, 0].sum(axis=-1)
    result[..., 1, 1] = confusion[..., 1:, 1:].sum(axis=(-1, -2))
    return result


def metrics_from_confusion(confusion):
    cm = np.asarray(confusion); support = cm.sum(axis=1); binary = binary_confusion(cm)
    return dict(n=int(cm.sum()), macro_f1=float(macro_f1(cm)),
                binary_macro_f1=float(macro_f1(binary)), accuracy=float(np.trace(cm) / cm.sum()),
                scam_recall=float(cm[2, 2] / support[2]) if support[2] else 0.,
                attack_misses=int(binary[1, 0]), legitimate_false_alarms=int(binary[0, 1]),
                scam_correct=int(cm[2, 2]), scam_support=int(support[2]),
                confusion=cm.tolist(), binary_confusion=binary.tolist())


def bootstrap_family_metrics(counts, rounds=2000, seed=42):
    """Resample n whole families with replacement, using identical draws for all models."""
    if type(rounds) is not int or rounds < 1 or len(counts) < 1:
        raise ValueError('Positive bootstrap rounds and family count required')
    counts = np.asarray(counts, dtype=np.int64)
    family_count = len(counts)
    draws = np.random.default_rng(seed).multinomial(family_count, np.full(family_count, 1 / family_count), size=rounds)
    samples = (draws @ counts.reshape(family_count, -1)).reshape(rounds, *counts.shape[1:])
    return {'macro_f1': macro_f1(samples), 'binary_macro_f1': macro_f1(binary_confusion(samples))}


def contrast_summary(observed, bootstrap, weights):
    weights = np.asarray(weights, dtype=float)
    # Four-term elementwise reductions avoid platform BLAS behavior and keep
    # the contrast arithmetic transparent (especially the interaction).
    delta = float((np.asarray(observed) * weights).sum())
    sampled = (np.asarray(bootstrap) * weights).sum(axis=-1)
    if not math.isfinite(delta) or not np.isfinite(sampled).all():
        raise ValueError('Nonfinite bootstrap contrast')
    low, high = np.quantile(sampled, [.025, .975], method='linear')
    return dict(delta=delta, ci95=[float(low), float(high)],
                interval_includes_zero=bool(low <= 0 <= high))


def load_fourway(source, bundle):
    """Verify metadata and dev bytes without opening any historical test file."""
    source = pathlib.Path(source); bundle = pathlib.Path(bundle)
    checks = load(bundle / 'checksums.json')
    frozen_plan_bytes = checked_bytes(bundle, 'plan.json', checks)
    if (source / 'plan.json').read_bytes() != frozen_plan_bytes:
        raise ValueError('Returned plan differs from the frozen bundle')
    plan = json.loads(frozen_plan_bytes)
    if plan.get('schema') != 'round3-fixed-update-v1' or plan.get('model_revision') != REVISION:
        raise ValueError('Unexpected fixed-update protocol or pretrained revision')
    runner_hash = sha_bytes(checked_bytes(bundle, 'train_transformer.py', checks))
    exporter_hash = sha_bytes(checked_bytes(bundle, 'export_xlmr_scores.py', checks))
    specs = {r['id']: r for r in plan['runs']}
    records = {}; predictions = {}; canonical = None; provenance = {}
    for run_id, variant in zip(RUNS, VARIANTS):
        spec = specs[run_id]
        if (spec.get('dataset') != variant or spec.get('seed') != 42 or spec.get('max_updates') != 1000
                or spec.get('input_format') != 'contents' or spec.get('context_policy') != 'head_tail'):
            raise ValueError('Unexpected four-way run specification')
        relative = 'datasets/' + variant + '/manifest.json'
        manifest_bytes = checked_bytes(bundle, relative, checks); manifest = json.loads(manifest_bytes)
        if manifest.get('classes') != CLASSES:
            raise ValueError('Unexpected canonical class order')
        rows = {}
        for part in DEV_PARTITIONS:
            path = 'datasets/' + variant + '/' + part + '.jsonl'
            # Verify only dev bytes against the frozen checksum table. read()
            # independently validates those same bytes against the data manifest.
            checked_bytes(bundle, path, checks)
            rows[part] = sorted(read(bundle / 'datasets' / variant, part), key=lambda row: row['id'])
            if (len({r['id'] for r in rows[part]}) != len(rows[part])
                    or any(type(r['label']) is not int or r['label'] not in [0, 1, 2] for r in rows[part])):
                raise ValueError('Invalid canonical development IDs or labels')
        identities = {part: [(r['id'], r['family'], r['label']) for r in rows[part]] for part in DEV_PARTITIONS}
        if canonical is None:
            canonical = rows
        elif identities != {part: [(r['id'], r['family'], r['label']) for r in canonical[part]] for part in DEV_PARTITIONS}:
            raise ValueError('The four runs must share identical development IDs/families/labels')
        folder = source / run_id
        payload = {name: load(folder / name) for name in RUN_RECORDS}
        report = verify_run(payload, spec, manifest, sha_bytes(manifest_bytes), runner_hash)
        if payload['run.json'].get('classes') != CLASSES:
            raise ValueError('Training run class order differs')
        score_path = folder / 'dev_scores.json'; scores = load(score_path)
        predictions[variant] = validate_score_export(scores, rows, payload['run.json'], payload['training_summary.json'])
        records[variant] = dict(verification=report, logged_validation=payload['validation_metrics.json'],
                                score_identity={key: scores[key] for key in ['model_weights_sha256', 'manifest_sha256', 'best_model_checkpoint']})
        for name in [*RUN_RECORDS, 'dev_scores.json']:
            provenance[run_id + '/' + name] = sha(folder / name)
    return canonical, predictions, records, dict(source_file_sha256=provenance,
              plan_sha256=sha_bytes(frozen_plan_bytes), runner_sha256=runner_hash, exporter_sha256=exporter_hash)


def review_text(report):
    pooled = {r['variant']: r for r in report['metrics'] if r['view'] == 'pooled'}
    base = pooled['base']; english = pooled['en_plus']
    logged_delta = (report['run_records']['en_plus']['logged_validation']['eval_macro_f1']
                    - report['run_records']['base']['logged_validation']['eval_macro_f1'])
    exported_delta = english['macro_f1'] - base['macro_f1']
    order_note = ('The pooled macro-F1 ordering of base and English-additions reverses between'
                  ' Trainer mixed precision and FP32 export.' if logged_delta * exported_delta < 0 else
                  'The pooled base/English-addition ordering should be interpreted alongside its paired interval.')
    risk_comparison = next(r for r in report['comparisons'] if r['view'] == 'pooled'
                           and r['contrast'] == 'en_plus_minus_base' and r['metric'] == 'macro_f1')
    interval_note = ('Their paired macro-F1 interval includes zero.' if risk_comparison['interval_includes_zero'] else
                     'Their paired macro-F1 interval excludes zero conditional on these fitted models.')
    lines = ['ROUND 3 — FOUR-WAY DEVELOPMENT ANALYSIS', '',
        'All four models retain the same bilingual base pool. English/Kazakh addition arms',
        'add 651 examples in that language; they are not monolingual models.', '',
        'Two numerical evaluations must remain distinct:',
        '1. Trainer checkpoint selection uses reported BF16 mixed precision.',
        '2. Returned logits were exported using the default FP32 inference path.',
        'The exported predictions differ slightly. Selection metrics are preserved;',
        'the following comparisons use the recomputed exported-score predictions.', '',
        'ORIGINAL CHECKPOINT-SELECTION MACRO-F1 (POOLED DEVELOPMENT)']
    for variant in VARIANTS:
        value = report['run_records'][variant]['logged_validation']['eval_macro_f1']
        lines.append(f'  {variant:8s} {value:.6f}')
    lines.extend(['', 'EXPORTED-SCORE DEVELOPMENT METRICS',
                  'variant    view       macro-F1  binary-F1  misses  false alarms  SCAM correct/support'])
    for row in report['metrics']:
        lines.append(f"{row['variant']:10s} {row['view']:10s} {row['macro_f1']:.6f}  {row['binary_macro_f1']:.6f}"
                     f"  {row['attack_misses']:6d}  {row['legitimate_false_alarms']:12d}"
                     f"  {row['scam_correct']}/{row['scam_support']}")
    lines.extend(['', 'SELECTED EXPLORATORY CONTRASTS',
                  'Delta = named addition/configuration minus its comparator; units are F1.'])
    for row in report['comparisons']:
        if row['contrast'] in ['en_plus_minus_base', 'kk_plus_minus_base', 'both_minus_base', 'interaction']:
            low, high = row['ci95']
            lines.append(f"  {row['view']:10s} {row['metric']:15s} {row['contrast']:22s}"
                         f" {row['delta']:+.6f}  [{low:+.6f}, {high:+.6f}]")
    lines.extend(['', 'INTERPRETATION AND LIMITS',
        order_note, interval_note,
        f"English additions change pooled attack misses {base['attack_misses']} -> {english['attack_misses']}",
        f"and legitimate false alarms {base['legitimate_false_alarms']} -> {english['legitimate_false_alarms']}.",
        f"Strict SCAM recognition changes {base['scam_correct']}/{base['scam_support']} -> "
        f"{english['scam_correct']}/{english['scam_support']} in the FP32 exports.",
        'Inspect this balance of errors rather than assigning a universal winning configuration.',
        'The pooled both-minus-base FP32 interval is negative, conditional on these fitted models.',
        'It does not establish a general harmful effect of additional bilingual data.',
        'The matrix was frozen before training. These contrasts/bootstrap analyses were formulated',
        'after aggregate development summaries were inspected; they are exploratory.',
        f"Whole-family bootstrap: {report['rounds']} draws, seed {report['seed']}; shared English/silver",
        'families stay together in pooled draws. Six pairwise contrasts plus one factorial',
        'interaction are examined over correlated metrics/views, without multiplicity correction.',
        'Intervals condition on one fitted seed and development-selected checkpoints. They do not',
        'include full seed, annotation, checkpoint-selection or new-domain uncertainty.',
        'No historical test files were opened or evaluated. Independent reviewed holdout is pending.',
        'Silver Kazakh and inherited source labels remain incompletely reviewed.',
        'Weight fingerprints are returned identities, not independent local replay of those weights.',
        'FP32-vs-Trainer per-ID prediction flips are unknown because original Trainer predictions',
        'were not returned. fp32_error_case_changes.json describes differences among FP32 models only.',
        '', 'NEXT EVIDENCE',
        'First export development scores with the matching recorded mixed-precision inference path',
        'from the existing checkpoints. Compare both precision paths without retraining or test use.',
        'Then complete independent language/label review and fresh evaluation. Additional fixed seeds',
        'can assess run variability. Any new budget or context experiment should be separately versioned.',
        '', 'FILES', 'analysis.json: full provenance, confusion matrices, original selection metrics and discrepancies.',
        'metrics.csv: independently recomputed FP32-export metrics.',
        'comparisons.csv: all pairwise/interaction deltas and family-bootstrap intervals.',
        'fp32_error_case_changes.json: case IDs/labels/predictions only; no raw conversation text.', ''])
    return '\n'.join(lines)


def analyze(source, bundle, out, rounds=2000, seed=42):
    out = pathlib.Path(out)
    if out.exists():
        raise ValueError('Choose a fresh versioned analysis output directory')
    rows, predictions, records, provenance = load_fourway(source, bundle)
    results = []; comparisons = []; differences = []; error_changes = []
    for view in VIEWS:
        partitions = DEV_PARTITIONS if view == 'pooled' else ['dev_en' if view == 'en' else 'dev_silver']
        selected = [row for part in partitions for row in rows[part]]
        truth = np.asarray([r['label'] for r in selected], dtype=int)
        predicted = np.stack([np.concatenate([predictions[variant][part] for part in partitions]) for variant in VARIANTS])
        families, counts = family_confusion_counts(truth, predicted, [r['family'] for r in selected])
        totals = counts.sum(axis=0)
        observed = {metric: np.array([metrics_from_confusion(matrix)[metric] for matrix in totals])
                    for metric in ['macro_f1', 'binary_macro_f1']}
        bootstrap = bootstrap_family_metrics(counts, rounds, seed)
        prefix = 'eval_' if view == 'pooled' else 'eval_en_' if view == 'en' else 'eval_kk_'
        for model, variant in enumerate(VARIANTS):
            metrics = metrics_from_confusion(totals[model]); logged = records[variant]['logged_validation']
            result = dict(view=view, variant=variant, run_id=RUNS[model], families=len(families), **metrics)
            results.append(result)
            deltas = {key: metrics[key] - logged[prefix + key] for key in
                      ['macro_f1', 'binary_macro_f1', 'accuracy', 'scam_recall', 'attack_misses', 'legitimate_false_alarms']}
            differences.append(dict(view=view, variant=variant,
                exported_fp32=dict(metrics), logged_selection={key: logged[prefix + key] for key in deltas},
                export_minus_logged=deltas,
                correct_count_delta=int(round(metrics['accuracy'] * metrics['n'] - logged[prefix + 'accuracy'] * metrics['n'])),
                individual_prediction_changes='Unknown: Trainer mixed-precision per-row predictions were not returned.'))
        for name, weights in CONTRASTS.items():
            for metric in observed:
                comparisons.append(dict(view=view, contrast=name, metric=metric, families=len(families), rows=len(selected),
                    **contrast_summary(observed[metric], bootstrap[metric], weights)))
        # Compact row-level differences refer only to FP32 exports, never infer
        # individual mixed-precision flips from aggregate validation summaries.
        if view == 'pooled':
            for row_index, row in enumerate(selected):
                labels = predicted[:, row_index]
                if len(set(labels.tolist())) > 1:
                    error_changes.append(dict(id=row['id'], family=row['family'], label=row['label'],
                        partition='dev_en' if row_index < len(rows['dev_en']) else 'dev_silver',
                        predictions={variant: int(labels[i]) for i, variant in enumerate(VARIANTS)}))
    report = dict(schema='round3-fourway-development-analysis-v1',
        scope='Development-only, exploratory paired family bootstrap of exported scores; no held-out test access.',
        analysis_timing='The data-ablation matrix was frozen before training; these pairwise/bootstrap/interaction analyses were specified after aggregate development summaries were inspected.',
        variant_descriptions=VARIANT_DESCRIPTIONS,
        addition_scope='All four models retain the bilingual base pool; an English/Kazakh addition arm changes the language of added examples, not the complete training language.',
        model_order=VARIANTS, classes=CLASSES, rounds=rounds, seed=seed,
        export_precision='FP32 inferred from the frozen exporter loading default weights without autocast; actual per-operation dtypes not independently traced.',
        selection_precision='Returned Trainer resources report BF16 autocast. Original selection metrics are preserved separately.',
        bootstrap='Resample whole families with replacement within each view; same sampled family multiplicities for all four fitted models; fixed three-class macro-F1. Pooled resampling retains EN/silver family coupling.',
        contrasts=CONTRASTS, metrics=results, comparisons=comparisons,
        precision_discrepancies=differences, run_records=records,
        provenance=dict(provenance, analysis_script_sha256=sha(__file__), numpy_version=np.__version__),
        limitations=['One seed and development-selected checkpoints; intervals are conditional on the fitted selected models.',
                    'Six pairwise comparisons plus one interaction, across correlated views/metrics; no multiplicity correction. All exploratory.',
                    'Silver Kazakh and source labels have incomplete independent review; historical development distribution.',
                    'Returned weight fingerprints are recorded but weights were not supplied/replayed; metadata and score consistency are verified.',
                    'FP32 export metrics differ slightly from Trainer mixed-precision selection metrics; original per-row selection predictions are unavailable.',
                    'F1 interactions are differences of nonlinear metrics, not isolated mechanistic or causal effects.'])
    out.mkdir(parents=True)
    (out/'analysis.json').write_text(json.dumps(report, indent=2))
    (out/'RESULT_REVIEW.txt').write_text(review_text(report))
    with (out/'metrics.csv').open('w', newline='') as stream:
        fields = ['view', 'variant', 'run_id', 'n', 'families', 'macro_f1', 'binary_macro_f1', 'accuracy',
                  'scam_recall', 'scam_correct', 'scam_support', 'attack_misses', 'legitimate_false_alarms']
        writer = csv.DictWriter(stream, fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(results)
    with (out/'comparisons.csv').open('w', newline='') as stream:
        fields = ['view', 'contrast', 'metric', 'rows', 'families', 'delta', 'ci95_low', 'ci95_high', 'interval_includes_zero']
        writer = csv.DictWriter(stream, fields); writer.writeheader()
        for item in comparisons:
            row = dict(item); low, high = row.pop('ci95'); writer.writerow(dict(row, ci95_low=low, ci95_high=high))
    (out/'fp32_error_case_changes.json').write_text(json.dumps(error_changes, indent=2))
    print('Recomputed FP32-export development macro-F1 (pooled / EN / silver KK):')
    for variant in VARIANTS:
        print(variant, [round(next(r['macro_f1'] for r in results if r['variant'] == variant and r['view'] == view), 6) for view in VIEWS])
    print('Saved exploratory family-cluster analysis:', out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=pathlib.Path, default=ROOT/'data/round3_gpu_bundle/round3_results (2)')
    parser.add_argument('--bundle', type=pathlib.Path, default=ROOT/'data/round3_gpu_bundle')
    parser.add_argument('--out', type=pathlib.Path, default=ROOT/'data/experiments/round3_2026-11-30/development_fourway')
    parser.add_argument('--rounds', type=int, default=2000); parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(); analyze(args.source, args.bundle, args.out, args.rounds, args.seed)


if __name__ == '__main__': main()
