"""CPU-only safeguards for native-gated, inference-only context crossover."""
import contextlib
import copy
import io
import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock
import zipfile

import replicate_round3 as seed
import round3_context_crossover as crossover
from prepare_round3_context_crossover import notebook


class FakeBackend:
    def __init__(self, test, mismatch=False):
        self.test, self.mismatch = test, mismatch
        self.active, self.loads, self.calls = None, [], []
    def load(self, folder):
        if self.active is not None:
            raise AssertionError('Two simultaneous models')
        self.active = 'base256' if folder.name == 'data_base_s42' else 'long512'
        self.loads.append(self.active)
        return {'tokenizer.json': 'fake-tokenizer-hash'}
    def infer(self, rows, run, evaluation_length, precision):
        self.calls.append((self.active, run['max_length'], evaluation_length, precision))
        applied = crossover.effective_run(run, evaluation_length)
        self.test.assertEqual(applied['max_length'], evaluation_length)
        parts = copy.deepcopy(self.test.native['partitions'])
        if self.mismatch:
            parts['dev_en'][0]['logits'] = [-1., 2., -1.]
        return parts, {name: {'rows': len(values), 'truncated': 0, 'windows': len(values)} for name, values in rows.items()}, {'synchronized_wall_seconds': 1., 'peak_allocated_bytes': 100}
    def release(self):
        self.active = None


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temporary.name)
        self.rows = {part: [dict(id=part + '_' + str(index), family='family_' + str(index),
                                label=index % 3, text='fixture only') for index in range(6)] for part in crossover.DEV_NAMES}
        self.native = dict(classes=seed.CLASSES, partition_selection='dev_only',
                           input_format='contents', context_policy='head_tail',
                           partitions={name: [dict(id=row['id'], family=row['family'], label=row['label'],
                                                   logits=[2. if index == row['label'] else -1. for index in range(3)])
                                               for row in values] for name, values in self.rows.items()})
        metrics = seed.metric_values(self.native['partitions'], self.rows)
        baseline = dict(id='data_base_s42', group='data_ablation', dataset='base', seed=42,
                        max_length=256, input_format='contents', context_policy='head_tail', window_overlap=64)
        self.dump('plan.json', {'runs': [baseline]})
        self.dump('checksums.json', {'metadata_only': True})
        (self.root / 'round3_context_crossover.py').write_bytes(pathlib.Path(crossover.__file__).read_bytes())
        for name in ['replicate_round3.py', 'ROUND3_REPLICATION_PLAN.json', 'round3_replication_tools_checksums.json']:
            self.dump(name, {'fixture': name})
        self.dump('datasets/base/manifest.json', {'fixture': 'development'})
        for name, rows in self.rows.items():
            path = self.root / 'datasets/base' / (name + '.jsonl')
            path.write_text('\n'.join(json.dumps(row) for row in rows))
        for part in ['train_en', 'train_silver', 'test_en', 'test_kk']:
            (self.root / 'datasets/base' / (part + '.jsonl')).write_text('MUST NOT BE OPENED')
        models = {}
        self.records = {}
        for model_id, length, run_id in [('base256', 256, 'data_base_s42'), ('long512', 512, 'context_long512_base_s42')]:
            spec = baseline if model_id == 'base256' else dict(baseline, id=run_id, group='context', max_length=512)
            folder = self.root / 'round3_results' / run_id
            folder.mkdir(parents=True)
            weight = folder / 'model.safetensors'; weight.write_bytes(model_id.encode())
            run = dict(spec, manifest_sha256=crossover.sha(self.root / 'datasets/base/manifest.json'))
            checkpoint = 'round3_results/' + run_id + '/checkpoint-1000'
            summary = dict(completed=True, best_model_checkpoint=checkpoint)
            for name, data in [('run.json', run), ('training_summary.json', summary), ('training_resources.json', {'fixture': True}),
                               ('validation_metrics.json', {'eval_' + key: value for key, value in metrics.items()}),
                               ('training_log.json', [])]:
                self.dump(folder.relative_to(self.root) / name, data)
            source_hashes = {name: crossover.sha(folder / name) for name in crossover.METADATA_NAMES if (folder / name).is_file()}
            natives = {}
            for precision in crossover.PRECISIONS:
                payload = dict(self.native, model_weights_sha256=crossover.sha(weight), best_model_checkpoint=checkpoint,
                               manifest_sha256=run['manifest_sha256'])
                path = pathlib.Path('native') / (model_id + '_' + precision + '.json')
                self.dump(path, payload)
                natives[precision] = dict(relative_path=path.as_posix(), sha256=crossover.sha(self.root / path))
            models[model_id] = dict(spec=spec, source_sha256=source_hashes, model_weights_sha256=crossover.sha(weight),
                                    best_model_checkpoint=checkpoint, native_exports=natives,
                                    native_metrics={precision: metrics for precision in crossover.PRECISIONS})
            self.records[model_id] = (run, summary, {'fixture': True})
        self.environment = {'fixture': 'CUDA environment; not queried in CPU tests'}
        self.plan = dict(schema='round3-context-crossover-v1', models=models,
                         source_sha256={name: crossover.sha(self.root / name) for name in ['plan.json', 'checksums.json', 'replicate_round3.py',
                                                                                       'ROUND3_REPLICATION_PLAN.json', 'round3_replication_tools_checksums.json']},
                         development_sha256={name: crossover.sha(self.root / name) for name in ['datasets/base/manifest.json', 'datasets/base/dev_en.jsonl', 'datasets/base/dev_silver.jsonl']},
                         completed_references={}, environment=self.environment)
        self.dump(crossover.PLAN_NAME, self.plan)
        self.rehash()
        helper = types.SimpleNamespace(FROZEN_SOURCES={}, FROZEN_PLAN_SHA=crossover.sha(self.root / 'plan.json'),
                                       FROZEN_CHECKSUMS_SHA=crossover.sha(self.root / 'checksums.json'),
                                       dev_rows=lambda root, spec: {name: [json.loads(line) for line in (pathlib.Path(root) / 'datasets/base' / (name + '.jsonl')).read_text().splitlines()] for name in crossover.DEV_NAMES},
                                       verify_run=lambda root, spec: self.records['base256' if spec['id'] == 'data_base_s42' else 'long512'],
                                       weight_path=lambda folder: folder / 'model.safetensors', metric_values=seed.metric_values,
                                       runtime_environment=lambda: self.environment,
                                       verify_environment=lambda current, expected: self.assertEqual(current, expected))
        self.helper = helper
        self.reference = mock.patch.object(crossover, 'reference_helper', return_value=helper)
        self.reference.start(); self.addCleanup(self.reference.stop)
        self.addCleanup(self.temporary.cleanup)

    def dump(self, name, value):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def rehash(self):
        self.dump(crossover.TOOLS_CHECKS, {name: crossover.sha(self.root / name) for name in [crossover.PLAN_NAME, 'round3_context_crossover.py']})

    def test_all_four_context_cells_both_modes_after_both_native_gates(self):
        before = {path: path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        backend = FakeBackend(self)
        report = crossover.infer_in_process(self.root, backend)
        self.assertEqual(report['status'], 'COMPLETED_NATIVE_REFERENCES_REPRODUCED')
        self.assertEqual(len(report['cells']), 8)
        self.assertEqual(backend.loads, ['base256', 'long512', 'base256', 'long512'])
        self.assertIsNone(backend.active)
        self.assertEqual([(call[0], call[1], call[2]) for call in backend.calls[:4]],
                         [('base256', 256, 256)] * 2 + [('long512', 512, 512)] * 2)
        self.assertTrue(all(item['passed'] for item in report['native_checks'].values()))
        self.assertEqual(crossover.verify_outputs(self.root)['status'], report['status'])
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content, path)

    def test_native_mismatch_stops_all_changed_caps_and_can_be_packaged(self):
        backend = FakeBackend(self, mismatch=True)
        report = crossover.infer_in_process(self.root, backend)
        self.assertEqual(report['status'], 'NATIVE_REPRODUCTION_MISMATCH')
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(backend.calls[0][1:3], (256, 256))
        self.assertIsNone(backend.active)
        self.assertEqual(crossover.verify_outputs(self.root)['status'], report['status'])
        archive = crossover.export_results(self.root)
        with zipfile.ZipFile(archive) as result:
            self.assertIn('outputs/report.json', result.namelist())
            self.assertFalse(any('.safetensors' in name or '.jsonl' in name for name in result.namelist()))

    def test_per_item_native_identity_is_required_even_when_metrics_match(self):
        first = copy.deepcopy(self.native)
        first['partitions']['dev_en'][0]['logits'] = [-1., 2., -1.]
        first['partitions']['dev_en'][3]['logits'] = [-1., -1., 2.]
        second = copy.deepcopy(first)
        second['partitions']['dev_en'][0]['logits'], second['partitions']['dev_en'][3]['logits'] = first['partitions']['dev_en'][3]['logits'], first['partitions']['dev_en'][0]['logits']
        metrics = seed.metric_values(first['partitions'], self.rows)
        self.assertEqual(metrics, seed.metric_values(second['partitions'], self.rows))
        check = crossover.native_comparison(second, first, metrics, metrics, self.rows)
        self.assertFalse(check['passed']); self.assertEqual(check['class_prediction_mismatches'], 2)

    def test_logit_differences_are_diagnostic_not_bitwise_gate(self):
        changed = copy.deepcopy(self.native)
        changed['partitions']['dev_en'][0]['logits'][0] += .0001
        metrics = seed.metric_values(changed['partitions'], self.rows)
        checked = crossover.native_comparison(changed, self.native, metrics, metrics, self.rows)
        self.assertTrue(checked['passed']); self.assertGreater(checked['max_absolute_logit_difference'], 0)

    def test_backend_failure_retains_message_traceback_and_releases_model(self):
        backend = FakeBackend(self)
        backend.infer = mock.Mock(side_effect=RuntimeError('specific CUDA allocation failure'))
        console = io.StringIO()
        with mock.patch('sys.stderr', console):
            report = crossover.infer_in_process(self.root, backend)
        self.assertEqual(report['status'], 'FAILED')
        self.assertIn('specific CUDA allocation failure', report['error_message'])
        self.assertIn('RuntimeError: specific CUDA allocation failure', console.getvalue())
        self.assertIsNone(backend.active)

    def test_maximum_override_does_not_mutate_saved_run_or_other_fields(self):
        original = self.records['base256'][0]; saved = copy.deepcopy(original)
        changed = crossover.effective_run(original, 512)
        self.assertEqual(original, saved)
        self.assertEqual({key for key in changed if changed[key] != original[key]}, {'max_length'})
        for bad in [dict(original, input_format='role_tags'), dict(original, context_policy='sliding_window')]:
            with self.assertRaises(ValueError):
                crossover.effective_run(bad, 512)

    def test_development_only_preflight_never_opens_train_test_or_optimizer(self):
        original_open = pathlib.Path.open
        opened = []
        def guard(path, *args, **kwargs):
            if path.suffix == '.jsonl':
                opened.append(path.name)
                self.assertIn(path.name, ['dev_en.jsonl', 'dev_silver.jsonl'])
            self.assertNotIn(path.name, ['optimizer.pt', 'scheduler.pt'])
            return original_open(path, *args, **kwargs)
        with mock.patch.object(pathlib.Path, 'open', guard):
            crossover.verify_stage(self.root)
        self.assertEqual(set(opened), {'dev_en.jsonl', 'dev_silver.jsonl'})

    def test_source_weight_native_export_and_single_factor_tamper_rejected(self):
        weight = self.root / 'round3_results/data_base_s42/model.safetensors'
        weight.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'weights differ'):
            crossover.verify_stage(self.root)
        weight.write_bytes(b'base256')
        self.plan['models']['long512']['spec']['input_format'] = 'role_tags'
        self.dump(crossover.PLAN_NAME, self.plan); self.rehash()
        with self.assertRaisesRegex(ValueError, 'Checkpoint settings differ'):
            crossover.verify_stage(self.root)

    def test_nonfinite_scores_wrong_labels_duplicate_ids_and_test_partition_rejected(self):
        for kind in ['nonfinite', 'label', 'duplicate', 'test']:
            payload = copy.deepcopy(self.native)
            if kind == 'nonfinite': payload['partitions']['dev_en'][0]['logits'][0] = float('nan')
            elif kind == 'label': payload['partitions']['dev_en'][0]['label'] = True
            elif kind == 'duplicate': payload['partitions']['dev_en'].append(payload['partitions']['dev_en'][0])
            else: payload['partitions']['test_en'] = []
            with self.assertRaises(ValueError): crossover.score_predictions(payload, self.rows)

    def test_existing_outputs_and_zip_are_preserved_without_new_child(self):
        crossover.infer_in_process(self.root, FakeBackend(self))
        before = (self.root / crossover.OUTPUT_DIR / 'report.json').read_bytes()
        launcher = mock.Mock()
        crossover.run_inference(self.root, launcher)
        launcher.assert_not_called()
        self.assertEqual((self.root / crossover.OUTPUT_DIR / 'report.json').read_bytes(), before)
        archive = crossover.export_results(self.root); original = archive.read_bytes()
        with self.assertRaisesRegex(ValueError, 'ZIP preserved'): crossover.export_results(self.root)
        self.assertEqual(archive.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, 'Existing crossover evidence'): crossover.infer_in_process(self.root, FakeBackend(self))

    def test_saved_context_provenance_and_native_status_are_recomputed(self):
        crossover.infer_in_process(self.root, FakeBackend(self))
        path = self.root / crossover.OUTPUT_DIR / 'base256_eval512_fp32.json'
        score = crossover.load(path); score['training_max_length'] = 512
        crossover.write(path, score)
        report_path = path.parent / 'report.json'; report = crossover.load(report_path)
        report['output_sha256'][path.name] = crossover.sha(path); crossover.write(report_path, report)
        with self.assertRaisesRegex(ValueError, 'context provenance'): crossover.verify_outputs(self.root)

    def test_real_backend_applies_cap_and_explicit_precision_and_releases_model(self):
        calls, modes, release = [], [], []
        class Encoded:
            truncated = 1
            def __init__(self, *args, **kwargs): pass
            def __len__(self): return 6
        def infer(rows, tokenizer, model, run, *args, **kwargs):
            calls.append(run['max_length'])
            return [[2. if index == row['label'] else -1. for index in range(3)] for row in rows]
        cuda = types.SimpleNamespace(reset_peak_memory_stats=lambda: None, synchronize=lambda: None,
                                     max_memory_allocated=lambda: 100, max_memory_reserved=lambda: 200,
                                     empty_cache=lambda: release.append(True))
        backend = crossover.CudaBackend.__new__(crossover.CudaBackend)
        backend.torch = types.SimpleNamespace(cuda=cuda, bfloat16='bf16',
                                              autocast=lambda **kwargs: (modes.append(kwargs['enabled']) or contextlib.nullcontext()))
        backend.exporter = types.SimpleNamespace(EncodedRows=Encoded, infer_logits=infer)
        backend.model = backend.tokenizer = backend.collator = object()
        backend.infer(self.rows, self.records['base256'][0], 512, 'bf16')
        self.assertEqual(calls, [512, 512]); self.assertEqual(modes, [True])
        with self.assertRaisesRegex(ValueError, 'one model'): backend.load(self.root)
        backend.release(); self.assertIsNone(backend.model); self.assertIsNone(backend.tokenizer); self.assertTrue(release)

    def test_notebook_uses_one_direct_inference_wrapper_no_install_train_or_tests(self):
        document = notebook()
        code = '\n'.join(''.join(cell['source']) for cell in document['cells'] if cell['cell_type'] == 'code')
        self.assertIn('run_inference(ROOT)', code)
        self.assertNotIn('pip install', code); self.assertNotIn('train_context', code); self.assertNotIn('historical-test', code)
        self.assertIn("if name.endswith('.ipynb')", code)


if __name__ == '__main__':
    unittest.main()
