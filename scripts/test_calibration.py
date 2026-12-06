"""Meaningful guards for dev-only calibration, policy freeze and score identity."""
import copy
import hashlib
import json
import pathlib
import tempfile
import unittest

import numpy as np
from calibrate_risk_scores import (B_WEIGHTS_SHA256, CLASSES, DEV_NAMES, TEST_NAMES,
    align_partition, calibration_metrics, digest, evaluate, family_split, fit,
    fit_temperature, probabilities, select_from_development, select_threshold,
    validate_envelope)


def fixture():
    references = {}; partitions = {}
    rng = np.random.default_rng(3)
    for name in DEV_NAMES:
        refs = []; scores = []
        for i in range(90):
            label = i % 3; ident = name + str(i)
            logits = rng.normal(size=3) * .8; logits[label] += 1.2
            ref = dict(id=ident, family='family-%03d' % i, label=label)
            refs.append(ref); scores.append(dict(ref, logits=logits.tolist()))
        references[name] = refs; partitions[name] = scores
    export = dict(classes=CLASSES, manifest_sha256='fixture-data', model_weights_sha256=B_WEIGHTS_SHA256,
                  best_model_checkpoint='checkpoint-2508', partitions=partitions)
    return export, references


class CalibrationTests(unittest.TestCase):
    def test_family_split_keeps_translations_together_and_is_reproducible(self):
        export, refs = fixture()
        rows = [r for n in DEV_NAMES for r in align_partition(export, n, refs[n])]
        first, second = family_split(rows)
        self.assertFalse({r['family'] for r in first} & {r['family'] for r in second})
        self.assertEqual(len(first) + len(second), len(rows))
        self.assertEqual(first, family_split(rows)[0])
        self.assertEqual({r['label'] for r in first}, {0, 1, 2})
        self.assertEqual({r['label'] for r in second}, {0, 1, 2})

    def test_test_scores_and_labels_cannot_change_selected_policy(self):
        export, refs = fixture()
        original = select_from_development(export, refs, 'fixture-data')[0]
        changed = copy.deepcopy(export)
        changed['partitions']['test_en'] = [{'label': 999, 'logits': [float('nan')]}]
        changed['partitions']['test_kk'] = 'intentionally invalid and must not be inspected during fit'
        selected = select_from_development(changed, refs, 'fixture-data')[0]
        self.assertEqual(original, selected)
        class DevOnly(dict):
            def get(self, key, *args):
                if key.startswith('test_'): raise AssertionError('Test accessed during selection')
                return super().get(key, *args)
        changed['partitions'] = DevOnly(changed['partitions'])
        self.assertEqual(original, select_from_development(changed, refs, 'fixture-data')[0])

    def test_positive_temperature_preserves_argmax_and_fit_improves_fit_nll(self):
        export, refs = fixture(); rows = export['partitions']['dev_en']
        logits = np.array([r['logits'] for r in rows]); labels = [r['label'] for r in rows]
        temperature = fit_temperature(logits, labels)
        self.assertGreater(temperature, 0)
        self.assertTrue(np.array_equal(logits.argmax(1), probabilities(logits, temperature).argmax(1)))
        before = calibration_metrics(logits, labels); after = calibration_metrics(logits, labels, temperature)
        self.assertLessEqual(after['nll'], before['nll'] + 1e-8)
        self.assertEqual(sum(b['count'] for b in after['bins']), len(rows))
        for bad in [0, -1, float('nan')]:
            with self.assertRaises(ValueError): probabilities(logits, bad)

    def test_threshold_uses_prespecified_objective_and_tie_break(self):
        best, search = select_threshold([.1, .2, .8, .9], [0, 0, 1, 2])
        self.assertEqual(best['binary_macro_f1'], 1.)
        self.assertEqual(best['threshold'], .5)
        self.assertEqual(len(search), 201)
        self.assertEqual(best, select_threshold([.1, .2, .8, .9], [0, 0, 1, 2])[0])
        with self.assertRaises(ValueError): select_threshold([1.2], [1])

    def test_invalid_identity_duplicate_or_misaligned_scores_are_rejected(self):
        export, refs = fixture()
        with self.assertRaises(ValueError): validate_envelope(export, 'different-data')
        with self.assertRaises(ValueError): validate_envelope(export, 'fixture-data', 'different-weights')
        export['partitions']['dev_en'][0]['logits'][0] = float('inf')
        with self.assertRaises(ValueError): align_partition(export, 'dev_en', refs['dev_en'])
        export, refs = fixture(); export['partitions']['dev_en'][0]['family'] = 'changed'
        with self.assertRaises(ValueError): align_partition(export, 'dev_en', refs['dev_en'])
        export, refs = fixture(); export['partitions']['dev_en'][0] = export['partitions']['dev_en'][1]
        with self.assertRaises(ValueError): align_partition(export, 'dev_en', refs['dev_en'])

    def test_real_file_protocol_freezes_before_test_and_rejects_changed_selection(self):
        export, refs = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp); data = root/'data'; data.mkdir(); reference = root/'reference'; reference.mkdir()
            for name in TEST_NAMES:
                refs[name] = [dict(id=name+str(i), family='test-family-'+str(i), label=i % 3) for i in range(6)]
                export['partitions'][name] = [dict(r, logits=(np.eye(3)[r['label']]*4).tolist()) for r in refs[name]]
                (reference/(name+'_predictions.json')).write_text(json.dumps([dict(r, predicted=r['label']) for r in refs[name]]))
            checksums = {}
            for name, rows in refs.items():
                path = data/(name+'.jsonl'); path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                checksums[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            manifest = data/'manifest.json'; manifest.write_text(json.dumps({'sha256': checksums}))
            export['manifest_sha256'] = hashlib.sha256(manifest.read_bytes()).hexdigest()
            source = root/'scores.json'; source.write_text(json.dumps(export)); out = root/'calibration'
            fit(source, data, out)
            self.assertTrue((out/'selection.json').exists())
            self.assertFalse((out/'historical_test_metrics.json').exists())
            result = evaluate(source, data, out, reference)
            self.assertEqual(result['total_original_labels_verified'], 12)
            with self.assertRaisesRegex(ValueError, 'already exists'): fit(source, data, out)
            (out/'historical_test_metrics.json').unlink()
            with (out/'selection.json').open('a') as stream: stream.write(' ')
            with self.assertRaisesRegex(ValueError, 'checksum'): evaluate(source, data, out, reference)


if __name__ == '__main__': unittest.main()
