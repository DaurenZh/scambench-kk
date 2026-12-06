"""Freeze dev-only calibration/threshold selection, then evaluate historical B scores.

This never changes the UI or primary merged-argmax classifier. Temperature is fit
on one development-family subset; the proposed binary threshold is selected on a
disjoint development-family subset. Test arrays are inspected only by evaluate.
"""
import argparse
import csv
import hashlib
import json
import pathlib

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from train_transformer import CLASSES, read

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEV_NAMES = ('dev_en', 'dev_silver')
TEST_NAMES = ('test_en', 'test_kk')
DEFAULT_SOURCE = ROOT / 'data/imports/round2_B_diagnostics_results/round2_B_xlmr_scores.json'
DEFAULT_DATA = ROOT / 'data/gpu_round2_expanded'
DEFAULT_OUT = ROOT / 'data/experiments/round3_2026-11-30/calibration_B'
DEFAULT_REFERENCE = ROOT / 'data/experiments/round2_2026-11-24/xlmr_B_verified'
B_WEIGHTS_SHA256 = '842a7542da824dad24af7baeeeebf92aca8dc4ab9266dbd2fcd99e9de385827f'
LIMITATIONS = [
    'Exploratory analysis on the repeatedly consulted historical test, not fresh confirmation.',
    'Original pooled development was already used to select the B checkpoint; its new subsets are not wholly independent model-selection data.',
    'Development contains English and machine-translated Kazakh, with inherited labels and incomplete independent semantic/label review.',
    'Temperature and threshold may not transfer to the native/reference Kazakh distribution or deployment prevalence.',
    'Ten-bin top-label ECE is a descriptive estimate, not proof of calibrated classwise or attack probabilities.',
    'No new model training, CUDA timing or deployment-policy activation is performed.',
]


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def dump(path, value):
    pathlib.Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def finite_logits(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError('Expected nonempty finite N x 3 logits')
    return values


def probabilities(logits, temperature=1.):
    logits = finite_logits(logits)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    scaled = logits / temperature
    return np.exp(scaled - logsumexp(scaled, axis=1, keepdims=True))


def labels_array(labels, length):
    result = np.asarray(labels)
    if result.shape != (length,) or result.dtype.kind not in 'iu' or not np.isin(result, [0, 1, 2]).all():
        raise ValueError('Expected aligned integer class labels 0, 1, 2')
    return result.astype(int)


def validate_envelope(export, manifest_sha256, expected_weights=B_WEIGHTS_SHA256):
    if export.get('classes') != CLASSES or export.get('manifest_sha256') != manifest_sha256:
        raise ValueError('Wrong dataset manifest or class order')
    if export.get('model_weights_sha256') != expected_weights:
        raise ValueError('Wrong model weight fingerprint')
    if not isinstance(export.get('best_model_checkpoint'), str) or not export['best_model_checkpoint']:
        raise ValueError('Missing selected checkpoint identity')
    if not isinstance(export.get('partitions'), dict):
        raise ValueError('Missing score partitions')


def align_partition(export, name, reference):
    rows = export['partitions'].get(name)
    if not isinstance(rows, list) or len(rows) != len(reference):
        raise ValueError('Wrong score partition size: ' + name)
    try:
        index = {r['id']: r for r in rows}
        expected = {r['id'] for r in reference}
    except (KeyError, TypeError) as exc:
        raise ValueError('Malformed score row') from exc
    if len(index) != len(rows) or len(expected) != len(reference) or set(index) != expected:
        raise ValueError('Missing or duplicate score IDs: ' + name)
    result = []
    for ref in reference:
        row = index[ref['id']]
        if row.get('family') != ref['family'] or row.get('label') != ref['label']:
            raise ValueError('Score label/family mismatch: ' + name)
        if isinstance(row['label'], bool) or row['label'] not in [0, 1, 2]:
            raise ValueError('Invalid label')
        values = finite_logits([row.get('logits')])[0]
        result.append(dict(id=row['id'], family=row['family'], label=row['label'], logits=values.tolist(), partition=name))
    return result


def family_split(rows, seed=42):
    families = sorted({r['family'] for r in rows}, key=lambda f: hashlib.sha256((str(seed) + '\0' + f).encode()).digest())
    if len(families) < 6:
        raise ValueError('At least six development families required')
    fit_families = set(families[:len(families) // 2])
    fit = [r for r in rows if r['family'] in fit_families]
    select = [r for r in rows if r['family'] not in fit_families]
    for part in [fit, select]:
        if {r['label'] for r in part} != {0, 1, 2}:
            raise ValueError('Deterministic dev-family split lacks a class; collect more dev data, do not search test performance')
    return fit, select


def nll(logits, labels, temperature=1.):
    scaled = finite_logits(logits) / temperature
    labels = labels_array(labels, len(scaled))
    return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    logits = finite_logits(logits); labels = labels_array(labels, len(logits))
    result = minimize_scalar(lambda log_t: nll(logits, labels, np.exp(log_t)), bounds=(-3., 3.), method='bounded', options={'xatol': 1e-10})
    if not result.success or not np.isfinite(result.fun):
        raise ValueError('Temperature optimization failed')
    return float(np.exp(result.x))


def binary_metrics(labels, prediction):
    truth = np.asarray(labels) != 0; prediction = np.asarray(prediction, dtype=bool)
    if prediction.shape != truth.shape:
        raise ValueError('Wrong binary prediction size')
    tp = int(np.sum(truth & prediction)); fn = int(np.sum(truth & ~prediction))
    fp = int(np.sum(~truth & prediction)); tn = int(np.sum(~truth & ~prediction))
    return dict(binary_macro_f1=float(f1_score(truth, prediction, labels=[False, True], average='macro', zero_division=0)),
                accuracy=float(accuracy_score(truth, prediction)), attack_precision=float(precision_score(truth, prediction, zero_division=0)),
                attack_recall=float(recall_score(truth, prediction, zero_division=0)),
                attack_misses=fn, legitimate_false_alarms=fp, attack_support=tp + fn, legitimate_support=tn + fp,
                confusion=dict(TN=tn, FP=fp, FN=fn, TP=tp))


def select_threshold(probability, labels):
    probability = np.asarray(probability, dtype=float)
    labels = labels_array(labels, len(probability))
    if probability.ndim != 1 or not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError('Invalid attack scores')
    search = []
    for threshold in np.linspace(0., 1., 201):
        metrics = binary_metrics(labels, probability >= threshold)
        search.append(dict(threshold=float(threshold), binary_macro_f1=metrics['binary_macro_f1'], attack_recall=metrics['attack_recall'],
                           attack_misses=metrics['attack_misses'], legitimate_false_alarms=metrics['legitimate_false_alarms']))
    best = max(search, key=lambda r: (r['binary_macro_f1'], r['attack_recall'], -abs(r['threshold'] - .5), -r['threshold']))
    return best, search


def calibration_metrics(logits, labels, temperature=1.):
    p = probabilities(logits, temperature); labels = labels_array(labels, len(p))
    confidence = p.max(1); correct = p.argmax(1) == labels
    bins = []; ece = 0.
    for i in range(10):
        selected = (confidence >= i / 10.) & ((confidence < (i + 1) / 10.) if i < 9 else (confidence <= 1.))
        count = int(selected.sum())
        accuracy = float(correct[selected].mean()) if count else None
        mean_confidence = float(confidence[selected].mean()) if count else None
        if count:
            ece += count / len(p) * abs(accuracy - mean_confidence)
        bins.append(dict(lower=i / 10., upper=(i + 1) / 10., count=count, accuracy=accuracy, mean_confidence=mean_confidence))
    one_hot = np.eye(3)[labels]
    return dict(nll=nll(logits, labels, temperature), multiclass_brier=float(np.mean(np.sum((p - one_hot) ** 2, axis=1))),
                top_label_ece_10_bins=float(ece), bins=bins)


def report_metrics(rows, temperature, threshold):
    logits = finite_logits([r['logits'] for r in rows]); labels = labels_array([r['label'] for r in rows], len(rows))
    pred = logits.argmax(1); calibrated = probabilities(logits, temperature)
    if not np.array_equal(pred, calibrated.argmax(1)):
        raise ValueError('Positive temperature changed argmax unexpectedly')
    return dict(n=len(rows), families=len({r['family'] for r in rows}),
                three_class_unchanged=dict(macro_f1=float(f1_score(labels, pred, labels=[0, 1, 2], average='macro', zero_division=0)), accuracy=float(accuracy_score(labels, pred))),
                raw_calibration=calibration_metrics(logits, labels), temperature_calibration=calibration_metrics(logits, labels, temperature),
                primary_merged_argmax=binary_metrics(labels, pred != 0),
                proposed_temperature_plus_threshold=binary_metrics(labels, calibrated[:, 1:].sum(1) >= threshold))


def select_from_development(export, references, manifest_sha256, seed=42, expected_weights=B_WEIGHTS_SHA256):
    """Access only DEV_NAMES, even if the envelope also contains test values."""
    validate_envelope(export, manifest_sha256, expected_weights)
    rows = [r for name in DEV_NAMES for r in align_partition(export, name, references[name])]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicated ID across development partitions')
    fit, select = family_split(rows, seed)
    temperature = fit_temperature([r['logits'] for r in fit], [r['label'] for r in fit])
    attack = probabilities([r['logits'] for r in select], temperature)[:, 1:].sum(1)
    best, search = select_threshold(attack, [r['label'] for r in select])
    selected = dict(schema='dev-calibration-policy-v1', status='frozen_before_test_evaluation', seed=seed,
                    classes=CLASSES, manifest_sha256=manifest_sha256, model_weights_sha256=export['model_weights_sha256'],
                    best_model_checkpoint=export['best_model_checkpoint'], development_scores_sha256=digest(rows),
                    temperature=temperature, attack_threshold=best['threshold'],
                    temperature_fit=dict(objective='Multiclass NLL on calibration-fit families only', log_temperature_bounds=[-3., 3.], rows=len(fit), families=len({r['family'] for r in fit}), row_ids=[r['id'] for r in fit]),
                    threshold_selection=dict(objective='Pooled binary macro-F1 on threshold-selection families only', fixed_grid='0..1 inclusive in steps of .005',
                                             tie_break='Higher attack recall, closer to .5, then smaller threshold', rows=len(select), families=len({r['family'] for r in select}),
                                             row_ids=[r['id'] for r in select], selected_development_metrics=best),
                    primary_binary_policy='Unchanged: three-class argmax, then merge SUSPICIOUS and SCAM into ATTACK',
                    proposed_binary_policy='Sum temperature-normalized SUSPICIOUS+SCAM scores >= frozen threshold; research comparison only, not activated',
                    limitations=LIMITATIONS)
    development = dict(calibration_fit=report_metrics(fit, temperature, best['threshold']), threshold_selection=report_metrics(select, temperature, best['threshold']))
    return selected, development, search, fit, select


def fit(source, data, output, seed=42):
    source = pathlib.Path(source); data = pathlib.Path(data); output = pathlib.Path(output)
    if output.exists():
        raise ValueError('Versioned calibration output already exists; choose a new output folder')
    export = load(source); manifest_sha256 = file_digest(data / 'manifest.json')
    references = {name: read(data, name) for name in DEV_NAMES}
    selected, development, search, fit_rows, selection_rows = select_from_development(export, references, manifest_sha256, seed)
    output.mkdir(parents=True)
    # Freeze first. Test partition arrays have not been aligned, inspected, or used.
    dump(output / 'selection.json', selected)
    (output / 'selection.sha256').write_text(file_digest(output / 'selection.json') + '\n')
    dump(output / 'development_metrics.json', development)
    with (output / 'threshold_search.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(search[0])); writer.writeheader(); writer.writerows(search)
    with (output / 'development_split.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'family', 'partition', 'subset']); writer.writeheader()
        for subset, rows in [('calibration_fit', fit_rows), ('threshold_selection', selection_rows)]:
            writer.writerows(dict(id=r['id'], family=r['family'], partition=r['partition'], subset=subset) for r in rows)
    print('Frozen dev-only selection:', output / 'selection.json', 'T=', round(selected['temperature'], 6), 'threshold=', selected['attack_threshold'])
    return selected


def evaluate(source, data, output, reference=DEFAULT_REFERENCE):
    source = pathlib.Path(source); data = pathlib.Path(data); output = pathlib.Path(output); reference = pathlib.Path(reference)
    if (output / 'historical_test_metrics.json').exists():
        raise ValueError('Historical evaluation already exists; do not overwrite evidence')
    selected_path = output / 'selection.json'
    if not selected_path.exists() or file_digest(selected_path) != (output / 'selection.sha256').read_text().strip():
        raise ValueError('Frozen selection missing or checksum mismatch')
    selected = load(selected_path)
    if selected.get('schema') != 'dev-calibration-policy-v1' or selected.get('status') != 'frozen_before_test_evaluation':
        raise ValueError('Wrong frozen selection schema/status')
    export = load(source); manifest_sha256 = file_digest(data / 'manifest.json')
    validate_envelope(export, manifest_sha256)
    for key in ['manifest_sha256', 'classes', 'model_weights_sha256', 'best_model_checkpoint']:
        if export[key] != selected[key]:
            raise ValueError('Frozen model/data identity changed')
    dev = [r for name in DEV_NAMES for r in align_partition(export, name, read(data, name))]
    if digest(dev) != selected['development_scores_sha256']:
        raise ValueError('Development scores changed since selection')
    metrics = {}; parity = {}; rows_csv = []
    for name in TEST_NAMES:
        rows = align_partition(export, name, read(data, name))
        saved = load(reference / (name + '_predictions.json'))
        index = {r['id']: r for r in saved}
        if len(index) != len(rows) or set(index) != {r['id'] for r in rows}:
            raise ValueError('Wrong saved benchmark IDs')
        predicted = np.asarray([r['logits'] for r in rows]).argmax(1)
        for row, pred in zip(rows, predicted):
            saved_row = index[row['id']]
            if (saved_row['label'], saved_row['family'], saved_row['predicted']) != (row['label'], row['family'], int(pred)):
                raise ValueError('Saved B reference prediction does not match exported logits')
        parity[name] = len(rows)
        result = report_metrics(rows, selected['temperature'], selected['attack_threshold']); metrics[name] = result
        for policy in ['primary_merged_argmax', 'proposed_temperature_plus_threshold']:
            for metric in ['binary_macro_f1', 'accuracy', 'attack_precision', 'attack_recall', 'attack_misses', 'legitimate_false_alarms']:
                rows_csv.append(dict(partition=name, policy=policy, metric=metric, value=result[policy][metric]))
        for policy in ['raw_calibration', 'temperature_calibration']:
            for metric in ['nll', 'multiclass_brier', 'top_label_ece_10_bins']:
                rows_csv.append(dict(partition=name, policy=policy, metric=metric, value=result[policy][metric]))
    report = dict(status='Exploratory historical-test evaluation after dev-only policy freeze', selection_sha256=file_digest(selected_path),
                  verified_original_B_predictions=parity, total_original_labels_verified=sum(parity.values()),
                  temperature=selected['temperature'], attack_threshold=selected['attack_threshold'], metrics=metrics,
                  definitions=dict(multiclass_brier='Mean sum of squared class-probability errors across all three classes, range 0..2',
                                   ece='10 fixed equal-width top-label confidence bins; sum count/N * abs(bin accuracy - bin mean confidence)',
                                   nll='Mean negative log probability assigned to the reference class'), limitations=LIMITATIONS)
    dump(output / 'historical_test_metrics.json', report)
    dump(output / 'evaluation_provenance.json', dict(
        score_export_sha256=file_digest(source), manifest_sha256=manifest_sha256,
        selected_policy_sha256=file_digest(selected_path),
        reference_predictions_sha256={name: file_digest(reference / (name + '_predictions.json')) for name in TEST_NAMES},
        script_sha256_at_provenance_export=file_digest(pathlib.Path(__file__)),
        source_fingerprint_stage='Recorded during post-freeze evaluation; test bytes do not enter the frozen selection fingerprint'))
    with (output / 'historical_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_csv[0])); writer.writeheader(); writer.writerows(rows_csv)
    lines = ['MODEL B — CALIBRATION AND PROPOSED BINARY POLICY', '', 'Status: exploratory historical-test analysis. The UI and primary classifier are unchanged.',
             'Selection used development families only; historical test results did not select temperature or threshold.',
             'Temperature: %.6f; proposed attack threshold: %.3f' % (selected['temperature'], selected['attack_threshold']), '']
    for name, result in metrics.items():
        before = result['primary_merged_argmax']; after = result['proposed_temperature_plus_threshold']
        lines += [name + ':', '  Primary binary macro-F1 %.4f; misses %d; false alarms %d.' % (before['binary_macro_f1'], before['attack_misses'], before['legitimate_false_alarms']),
                  '  Proposed policy macro-F1 %.4f; misses %d; false alarms %d.' % (after['binary_macro_f1'], after['attack_misses'], after['legitimate_false_alarms']),
                  '  NLL %.4f -> %.4f; top-label ECE %.4f -> %.4f.' % (result['raw_calibration']['nll'], result['temperature_calibration']['nll'], result['raw_calibration']['top_label_ece_10_bins'], result['temperature_calibration']['top_label_ece_10_bins']), '']
    lines += ['Limitations:'] + ['- ' + s for s in LIMITATIONS]
    (output / 'RESULT_REVIEW.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines[:16])); return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fit', 'evaluate', 'run'])
    parser.add_argument('--scores', type=pathlib.Path, default=DEFAULT_SOURCE)
    parser.add_argument('--data', type=pathlib.Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument('--reference', type=pathlib.Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.command in ['fit', 'run']: fit(args.scores, args.data, args.output, args.seed)
    if args.command in ['evaluate', 'run']: evaluate(args.scores, args.data, args.output, args.reference)


if __name__ == '__main__': main()
