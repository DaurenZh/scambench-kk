"""Guard immutable, development-only verification of native-gated crossover returns."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import import_round3_context_crossover as importer
import replicate_round3 as seed
from test_round3_replication import ENV


def encoded(value):
    return json.dumps(value).encode('utf-8')


def fixture():
    rows = {part: [dict(id=part + str(i), family='family' + str(i), label=i % 3,
                        language='en' if part == 'dev_en' else 'kk', text='fixture only')
                   for i in range(6)] for part in importer.audit.DEV_NAMES}
    native = dict(classes=importer.audit.CLASSES, partition_selection='dev_only',
                  partitions={part: [dict(id=row['id'], family=row['family'], label=row['label'],
                                          logits=[2. if k == row['label'] else -1. for k in range(3)])
                                      for row in values] for part, values in rows.items()})
    metrics = importer.metrics(native, rows)
    runs, models = {}, {}
    files = {}
    for model, length in [('base256', 256), ('long512', 512)]:
        run = dict(max_length=length, input_format='contents', context_policy='head_tail', window_overlap=64,
                   manifest_sha256='a' * 64, dev_truncated=0)
        record = dict(model_weights_sha256=('b' if model == 'base256' else 'c') * 64,
                      best_model_checkpoint='round3_results/' + model + '/checkpoint-1000',
                      source_sha256={'run.json': 'd' * 64}, native_metrics={mode: metrics for mode in importer.MODES})
        runs[model], models[model] = run, record
        for mode in importer.MODES:
            files['native_references/' + model + '_' + mode + '.json'] = encoded(native)
    plan = dict(environment=copy.deepcopy(ENV), models=models)
    report = dict(schema='round3-context-crossover-result-v1', status='COMPLETED_NATIVE_REFERENCES_REPRODUCED',
                  sidecar_sha256=importer.SIDECAR_SHA, executed_helper_sha256=importer.HELPER_SHA,
                  parameter_updates=0, training_corpora_read=False, test_partitions_read=False,
                  native_bf16_acceleration_claimed=False, environment=copy.deepcopy(ENV),
                  cells={}, output_sha256={}, native_checks={},
                  tokenizer_sha256={model: {name: 'f' * 64 for name in ['tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']}
                                    for model in importer.MODELS})
    for model in importer.MODELS:
        for cap in [256, 512]:
            for mode in importer.MODES:
                name = importer.crossover.cell_id(model, cap, mode)
                score = importer.crossover.build_score(model, models[model], runs[model], cap, mode, native['partitions'])
                files['outputs/' + name + '.json'] = encoded(score)
                report['output_sha256'][name + '.json'] = importer.sha_bytes(files['outputs/' + name + '.json'])
                report['cells'][name] = dict(model_id=model, training_max_length=runs[model]['max_length'], evaluation_max_length=cap,
                                            precision=mode, metrics=copy.deepcopy(metrics),
                                            token_counts={part: dict(rows=6, windows=6, truncated=0) for part in rows},
                                            resources=dict(synchronized_wall_seconds=1., peak_allocated_bytes=100,
                                                           peak_reserved_bytes=200, scope='This inference cell, including tokenization; not training or a warmed latency benchmark.'))
                if cap == runs[model]['max_length']:
                    report['native_checks'][name] = importer.crossover.native_comparison(score, native, metrics, metrics, rows)
    files['outputs/report.json'] = encoded(report)
    return files, plan, rows, runs


def edit_score(args, cell, mutate):
    files = args[0]; name = 'outputs/' + cell + '.json'; score = importer.parse(files[name])
    mutate(score); files[name] = encoded(score)
    report = importer.parse(files['outputs/report.json'])
    report['output_sha256'][cell + '.json'] = importer.sha_bytes(files[name])
    files['outputs/report.json'] = encoded(report)


def edit_report(args, mutate):
    value = importer.parse(args[0]['outputs/report.json']); mutate(value)
    args[0]['outputs/report.json'] = encoded(value)


class CrossoverImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        path = self.root / 'data/round3_replication_tools/ROUND3_REPLICATION_PLAN.json'
        path.parent.mkdir(parents=True); path.write_bytes(encoded(dict(environment=ENV)))
        self.root_patch = patch.object(importer, 'ROOT', self.root)
        self.root_patch.start(); self.addCleanup(self.root_patch.stop)

    def test_all8_cells144_metrics_and4_native_checks_recompute_without_mutation(self):
        args = fixture(); before = copy.deepcopy(args)
        report, cells = importer.verify_cells(*args)
        self.assertEqual(len(cells), 8); self.assertEqual(sum(len(c['metrics']) for c in cells.values()), 144)
        self.assertEqual(len(report['native_checks']), 4)
        self.assertTrue(all(c['passed'] for c in report['native_checks'].values()))
        self.assertEqual(args, before)
        contrasts = importer.contrasts(cells)
        self.assertEqual(contrasts['within_model_crossed_minus_native']['bf16']['base256']['macro_f1'], 0.)

    def test_caps_precision_identity_and_only_max_length_override_are_strict(self):
        for field, value in [('training_max_length', 512), ('evaluation_max_length', 256),
                             ('model_id', 'long512'), ('input_format', 'role_tags'),
                             ('context_policy', 'sliding_window'), ('source_run_sha256', 'e' * 64),
                             ('model_weights_sha256', 'e' * 64), ('manifest_sha256', 'e' * 64),
                             ('best_model_checkpoint', 'foreign/checkpoint-1000')]:
            args = fixture(); edit_score(args, 'base256_eval512_bf16', lambda x: x.update({field: value}))
            with self.subTest(field=field), self.assertRaises(ValueError): importer.verify_cells(*args)
        for key, value in [('native_bf16', True), ('bf16_autocast_enabled', False), ('forward', 'fp32'), ('weights_dtype', 'float16')]:
            args = fixture(); edit_score(args, 'base256_eval512_bf16', lambda x: x['precision_provenance'].update({key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError): importer.verify_cells(*args)

    def test_test_partitions_bad_ids_labels_logits_and_prompt_fields_rejected(self):
        for kind in ['test', 'duplicate', 'family', 'bool', 'nan', 'inf', 'string', 'prompt', 'top_prompt']:
            args = fixture()
            def mutate(score):
                row = score['partitions']['dev_en'][0]
                if kind == 'test': score['partitions']['test_en'] = []
                elif kind == 'duplicate': row['id'] = score['partitions']['dev_en'][1]['id']
                elif kind == 'family': row['family'] = 'other'
                elif kind == 'bool': row['label'] = False
                elif kind == 'nan': row['logits'][0] = float('nan')
                elif kind == 'inf': row['logits'][0] = float('inf')
                elif kind == 'string': row['logits'][0] = '2'
                elif kind == 'prompt': row['text'] = 'must not be exported'
                else: score['messages'] = ['must not be exported']
            edit_score(args, 'base256_eval512_bf16', mutate)
            with self.subTest(kind=kind), self.assertRaises(ValueError): importer.verify_cells(*args)

    def test_forged_metrics_and_output_hashes_rejected(self):
        args = fixture(); edit_report(args, lambda x: x['cells']['base256_eval512_bf16']['metrics'].update(macro_f1=.9))
        with self.assertRaisesRegex(ValueError, 'metrics'): importer.verify_cells(*args)
        args = fixture(); edit_report(args, lambda x: x['output_sha256'].update(base256_eval512_bf16='e' * 64))
        with self.assertRaisesRegex(ValueError, 'eight cells'): importer.verify_cells(*args)
        args = fixture(); edit_report(args, lambda x: x['output_sha256'].__setitem__('base256_eval512_bf16.json', 'e' * 64))
        with self.assertRaisesRegex(ValueError, 'checksum'): importer.verify_cells(*args)

    def test_equal_aggregate_native_metrics_do_not_hide_changed_individual_predictions(self):
        args = fixture(); files, plan, rows, runs = args
        native = importer.parse(files['native_references/base256_bf16.json'])
        # Two same-gold-class examples receive different wrong predictions.
        native['partitions']['dev_en'][0]['logits'] = [-1., 2., -1.]
        native['partitions']['dev_en'][3]['logits'] = [-1., -1., 2.]
        files['native_references/base256_bf16.json'] = encoded(native)
        score_name = 'outputs/base256_eval256_bf16.json'; actual = importer.parse(files[score_name])
        actual['partitions'] = copy.deepcopy(native['partitions'])
        actual['partitions']['dev_en'][0]['logits'], actual['partitions']['dev_en'][3]['logits'] = actual['partitions']['dev_en'][3]['logits'], actual['partitions']['dev_en'][0]['logits']
        expected_metrics = importer.metrics(native, rows); actual_metrics = importer.metrics(actual, rows)
        self.assertEqual(expected_metrics, actual_metrics)
        plan['models']['base256']['native_metrics']['bf16'] = expected_metrics
        report = importer.parse(files['outputs/report.json'])
        report['cells']['base256_eval256_bf16']['metrics'] = actual_metrics
        # Claim the pre-swap native comparison: aggregate metrics are identical.
        report['native_checks']['base256_eval256_bf16'] = importer.crossover.native_comparison(native, native, expected_metrics, expected_metrics, rows)
        files[score_name] = encoded(actual); report['output_sha256']['base256_eval256_bf16.json'] = importer.sha_bytes(files[score_name])
        files['outputs/report.json'] = encoded(report)
        with self.assertRaisesRegex(ValueError, 'native prediction'): importer.verify_cells(*args)

    def test_missing_cells_unpassed_native_or_parameter_updates_cannot_claim_completion(self):
        cases = [lambda x: x.update(status='NATIVE_REPRODUCTION_MISMATCH'),
                 lambda x: x.update(parameter_updates=1), lambda x: x.update(parameter_updates=False),
                 lambda x: x.update(training_corpora_read=True), lambda x: x.update(test_partitions_read=True),
                 lambda x: x.update(native_bf16_acceleration_claimed=True),
                 lambda x: x['cells'].pop('base256_eval512_bf16'),
                 lambda x: x['native_checks'].pop('base256_eval256_bf16'),
                 lambda x: x['native_checks']['base256_eval256_bf16'].update(passed=False)]
        for mutate in cases:
            args = fixture(); edit_report(args, mutate)
            with self.assertRaises(ValueError): importer.verify_cells(*args)

    def test_resources_counts_and_tokenizer_provenance_checked(self):
        cases = [lambda x: x['cells']['base256_eval512_bf16']['resources'].update(synchronized_wall_seconds=float('nan')),
                 lambda x: x['cells']['base256_eval512_bf16']['resources'].update(peak_reserved_bytes=1),
                 lambda x: x['cells']['base256_eval512_bf16']['token_counts']['dev_en'].update(rows=5),
                 lambda x: x['cells']['base256_eval512_bf16']['token_counts']['dev_en'].update(truncated=True),
                 lambda x: x['cells']['base256_eval512_bf16']['token_counts']['dev_en'].update(truncated=1),
                 lambda x: x['tokenizer_sha256']['long512'].update({'tokenizer.json': 'e' * 64}),
                 lambda x: x['environment'].update(native_bf16=True)]
        for mutate in cases:
            args = fixture(); edit_report(args, mutate)
            with self.assertRaises(ValueError): importer.verify_cells(*args)

    def test_exact29_inventory_rejects_weights_tests_and_symlinks_before_reading(self):
        self.assertEqual(len(importer.expected_files()), 29)
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp)
            for name in importer.expected_files():
                path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b'fixture')
            self.assertEqual(set(importer.returned_files(root)), importer.expected_files())
            (root / 'outputs/base256_eval512_bf16.json').unlink()
            with self.assertRaisesRegex(ValueError, 'all 29'): importer.returned_files(root)
        for name in ['test_en.jsonl', 'model.safetensors']:
            with tempfile.TemporaryDirectory() as temp:
                (pathlib.Path(temp) / name).write_bytes(b'not read')
                with patch.object(pathlib.Path, 'read_bytes', side_effect=AssertionError('content opened')):
                    with self.assertRaisesRegex(ValueError, 'Unexpected result file'): importer.returned_files(temp)
        with tempfile.TemporaryDirectory() as temp:
            root = pathlib.Path(temp); target = root / 'outputs/report.json'; target.parent.mkdir()
            target.write_bytes(b'x'); (root / 'link').symlink_to(target)
            with self.assertRaisesRegex(ValueError, 'symlinks'): importer.returned_files(root)

    def test_sidecar_tamper_stops_before_any_source_access(self):
        with self.assertRaisesRegex(ValueError, 'sidecar'):
            importer.verify_trust({importer.SIDECAR: b'changed'}, 'missing', 'missing', 'missing', 'missing')

    def test_existing_or_nested_output_rejected_before_source_validation(self):
        source = self.root / 'source'; source.mkdir(); out = self.root / 'out'; out.mkdir()
        with patch.object(importer, 'verify_returned', side_effect=AssertionError('source opened')):
            with self.assertRaisesRegex(ValueError, 'fresh versioned'):
                importer.import_returned(source, self.root/'b', self.root/'t', self.root/'p', self.root/'l', out)
            with self.assertRaisesRegex(ValueError, 'outside frozen'):
                importer.import_returned(source, self.root/'b', self.root/'t', self.root/'p', self.root/'l', source/'nested')

    def test_cell_validation_never_opens_training_test_or_initializes_cuda(self):
        original = pathlib.Path.read_bytes
        def guard(path, *args, **kwargs):
            self.assertFalse(path.name.startswith(('train_', 'test_')))
            self.assertFalse(path.name.endswith(('.safetensors', '.bin', '.pt')))
            return original(path, *args, **kwargs)
        with patch.object(pathlib.Path, 'read_bytes', guard), patch.object(seed, 'runtime_environment', side_effect=AssertionError('CUDA initialized')):
            importer.verify_cells(*fixture())


if __name__ == '__main__':
    unittest.main()
