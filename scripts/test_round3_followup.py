"""Protect frozen endpoint runs and dev-only follow-up exports without GPU use."""
import copy
import hashlib
import json
import pathlib
import tempfile
import types
import unittest
from unittest import mock
import zipfile

import followup_round3 as followup
from prepare_round3_followup import notebook


def dump(path, value):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def entry(run_id):
    dataset = run_id.removeprefix('data_').removesuffix('_s42')
    return dict(id=run_id, dataset=dataset, model='FacebookAI/xlm-roberta-base',
                model_revision='fixture-revision', seed=42, target='risk', variant='mixed',
                batch_size=1, accumulation=32, optimizer='adafactor', max_updates=1000,
                eval_every_updates=250, warmup_updates=100, learning_rate=2e-5,
                early_stopping_patience=0, max_length=256, input_format='contents',
                context_policy='head_tail', window_overlap=64)


def completed(root, run_id):
    config = entry(run_id); dataset = root/'datasets'/config['dataset']
    run = dict(config, smoke=False, classes=followup.CLASSES,
               manifest_sha256=followup.sha(dataset/'manifest.json'))
    folder = root/'round3_results'/run_id
    dump(folder/'run.json', run)
    dump(folder/'training_summary.json', dict(completed=True, global_step=1000,
         actual_optimizer_updates=1000, best_model_checkpoint='round3_results\\'+run_id+'\\checkpoint-1000'))
    (folder/'model.safetensors').write_bytes(b'local-only fixture weights')


def write_scores(root, run_id):
    config = entry(run_id); folder = root/'round3_results'/run_id
    run = followup.load(folder/'run.json'); summary = followup.load(folder/'training_summary.json')
    partitions = {}
    for name in ['dev_en', 'dev_silver']:
        rows = [json.loads(line) for line in (root/'datasets'/config['dataset']/(name+'.jsonl')).read_text().splitlines()]
        partitions[name] = [dict(id=r['id'], family=r['family'], label=r['label'], logits=[0., .5, 1.]) for r in rows]
    value = dict(manifest_sha256=run['manifest_sha256'], classes=followup.CLASSES,
                 model_weights_sha256=followup.sha(folder/'model.safetensors'),
                 best_model_checkpoint=summary['best_model_checkpoint'], partition_selection='dev_only',
                 partitions=partitions, input_format='contents', context_policy='head_tail', window_overlap=64)
    dump(folder/'dev_scores.json', value)


def fixture(root):
    dump(root/'plan.json', {'runs': [entry(name) for name in followup.DATA_RUNS]})
    for run_id in followup.DATA_RUNS:
        dataset = root/'datasets'/entry(run_id)['dataset']; dataset.mkdir(parents=True)
        hashes = {}
        for name in ['dev_en', 'dev_silver']:
            path = dataset/(name+'.jsonl')
            path.write_text(''.join(json.dumps(dict(id=name+str(i), family='family'+str(i), label=i, text='fixture text'))+'\n' for i in range(3)))
            hashes[path.name] = followup.sha(path)
        dump(dataset/'manifest.json', {'sha256': hashes})
    for run_id in followup.ENDPOINT_RUNS: completed(root, run_id)
    files = [root/'plan.json', *root.glob('datasets/*/*')]
    checks = {str(path.relative_to(root)): followup.sha(path) for path in files if path.is_file()}
    dump(root/'checksums.json', checks)


class FollowupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = pathlib.Path(self.temp.name).resolve()
        fixture(self.root)
    def tearDown(self):
        self.temp.cleanup()
    def test_original_plan_and_completed_budgets_are_verified(self):
        followup.verify_existing_bundle(self.root, followup.sha(self.root/'plan.json'))
        with self.assertRaisesRegex(ValueError, 'plan hash'):
            followup.verify_existing_bundle(self.root, 'wrong')
        path = self.root/'round3_results/data_base_s42/training_summary.json'
        summary = followup.load(path); summary['global_step'] = 999; dump(path, summary)
        with self.assertRaisesRegex(ValueError, 'budget'):
            followup.verify_completed_run(self.root, 'data_base_s42')
    def test_export_uses_development_only_and_equals_output_file(self):
        calls = []
        def launcher(script, *arguments, **kwargs):
            calls.append((script, arguments, kwargs)); write_scores(self.root, 'data_base_s42')
        path = followup.export_dev_scores(self.root, 'data_base_s42', launcher)
        self.assertTrue(path.is_file())
        script, values, kwargs = calls[0]
        self.assertEqual(script, 'export_xlmr_scores.py')
        self.assertEqual(values[values.index('--partitions')+1], 'dev_only')
        self.assertNotIn('--output', values)
        self.assertTrue(any(value.startswith('--output=') and value.endswith('dev_scores.json') for value in values))
        self.assertEqual(kwargs['cwd'], self.root)
    def test_matching_existing_scores_are_reused_without_launcher(self):
        write_scores(self.root, 'data_base_s42'); launcher = mock.Mock()
        original = (self.root/'round3_results/data_base_s42/dev_scores.json').read_bytes()
        followup.export_dev_scores(self.root, 'data_base_s42', launcher)
        launcher.assert_not_called()
        self.assertEqual((self.root/'round3_results/data_base_s42/dev_scores.json').read_bytes(), original)
    def test_incompatible_existing_scores_are_preserved(self):
        write_scores(self.root, 'data_base_s42'); path = self.root/'round3_results/data_base_s42/dev_scores.json'
        value = followup.load(path); value['model_weights_sha256'] = 'wrong'; dump(path, value)
        original = path.read_bytes(); launcher = mock.Mock()
        with self.assertRaisesRegex(ValueError, 'preserved'):
            followup.export_dev_scores(self.root, 'data_base_s42', launcher)
        self.assertEqual(path.read_bytes(), original); launcher.assert_not_called()
    def test_score_files_with_test_partitions_or_invalid_logits_are_rejected(self):
        write_scores(self.root, 'data_base_s42'); path = self.root/'round3_results/data_base_s42/dev_scores.json'
        original = followup.load(path)
        value = copy.deepcopy(original); value['partitions']['test_en'] = []; dump(path, value)
        with self.assertRaisesRegex(ValueError, 'development partitions only'):
            followup.verify_dev_scores(self.root, 'data_base_s42')
        value = copy.deepcopy(original); value['partitions']['dev_en'][0]['logits'] = [0, float('nan'), 1]; dump(path, value)
        with self.assertRaisesRegex(ValueError, 'logits'):
            followup.verify_dev_scores(self.root, 'data_base_s42')
    def test_new_addition_runs_smoke_then_train_in_process(self):
        calls = []
        def runner(arguments):
            calls.append(arguments)
            if arguments[0] == 'train': completed(self.root, 'data_en_plus_s42')
        status = followup.run_addition(self.root, 'data_en_plus_s42', runner_main=runner)
        self.assertEqual(status, 'trained')
        self.assertEqual([args[0] for args in calls], ['smoke', 'train'])
        self.assertTrue(all('--bundle' in args and '--run' in args for args in calls))
    def test_completed_and_interrupted_runs_are_never_restarted(self):
        completed(self.root, 'data_en_plus_s42'); runner = mock.Mock()
        self.assertEqual(followup.run_addition(self.root, 'data_en_plus_s42', runner_main=runner), 'already_completed')
        runner.assert_not_called()
        (self.root/'round3_results/data_kk_plus_s42').mkdir()
        with self.assertRaisesRegex(ValueError, 'RESUME'):
            followup.run_addition(self.root, 'data_kk_plus_s42', runner_main=runner)
        runner.assert_not_called()
        def resume(arguments):
            self.assertEqual(arguments[0], 'resume'); completed(self.root, 'data_kk_plus_s42')
        self.assertEqual(followup.run_addition(self.root, 'data_kk_plus_s42', resume=True, runner_main=resume), 'resumed')
    def test_incomplete_smoke_is_preserved_and_blocks_new_training(self):
        folder = self.root/'round3_smoke/data_en_plus_s42'; folder.mkdir(parents=True)
        runner = mock.Mock()
        with self.assertRaisesRegex(ValueError, 'incomplete smoke'):
            followup.run_addition(self.root, 'data_en_plus_s42', runner_main=runner)
        runner.assert_not_called(); self.assertTrue(folder.is_dir())
    def test_completed_smoke_is_reused_only_when_its_run_identity_matches(self):
        run_id = 'data_en_plus_s42'; config = entry(run_id)
        smoke = self.root/'round3_smoke'/run_id
        dump(smoke/'run.json', dict(config, smoke=True, max_updates=2,
             manifest_sha256=followup.sha(self.root/'datasets/en_plus/manifest.json')))
        dump(smoke/'training_summary.json', dict(completed=True, global_step=2))
        calls = []
        def runner(arguments): calls.append(arguments); completed(self.root, run_id)
        followup.run_addition(self.root, run_id, runner_main=runner)
        self.assertEqual([arguments[0] for arguments in calls], ['train'])
        other = self.root/'round3_smoke/data_kk_plus_s42'
        dump(other/'run.json', dict(config, smoke=True, max_updates=2, manifest_sha256='wrong'))
        dump(other/'training_summary.json', dict(completed=True, global_step=2))
        with self.assertRaisesRegex(ValueError, 'smoke differs'):
            followup.run_addition(self.root, 'data_kk_plus_s42', runner_main=mock.Mock())
    def test_appending_scores_is_repeatable_without_duplicate_zip_paths(self):
        write_scores(self.root, 'data_base_s42'); write_scores(self.root, 'data_both_s42')
        archive = self.root/'round3_results.zip'
        with zipfile.ZipFile(archive, 'w') as target: target.writestr('summary.json', '{}')
        followup.append_dev_scores(self.root); followup.append_dev_scores(self.root)
        with zipfile.ZipFile(archive) as target:
            names = target.namelist()
            self.assertEqual(len(names), len(set(names)))
            self.assertEqual(set(names), {'summary.json', 'data_base_s42/dev_scores.json', 'data_both_s42/dev_scores.json'})
            self.assertFalse(any('model.safetensors' in name for name in names))
    def test_dtype_diagnostic_excludes_emulation_when_supported(self):
        calls = []
        def supported(including_emulation=True): calls.append(including_emulation); return including_emulation
        cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: 'fixture GPU',
             get_device_capability=lambda _: (7, 5), is_bf16_supported=supported)
        result = followup.dtype_diagnostic(types.SimpleNamespace(cuda=cuda))
        self.assertIs(result['native_bf16'], False); self.assertEqual(calls, [False, True])
        cuda.is_bf16_supported = lambda: True
        self.assertEqual(followup.dtype_diagnostic(types.SimpleNamespace(cuda=cuda))['native_bf16'], 'not established')
    def test_notebook_uses_existing_runner_and_has_no_test_evaluation_or_installs(self):
        notebook(self.root)
        document = json.loads((self.root/'16_round3_followup.ipynb').read_text())
        code = '\n'.join(''.join(cell['source']) for cell in document['cells'] if cell['cell_type'] == 'code')
        self.assertIn('from run_round3 import main as run_round3', code)
        self.assertNotIn('run_logged', code)
        self.assertNotIn("['evaluate'", code)
        self.assertNotIn('historical-test', code)
        self.assertNotIn('pip install', code)
        self.assertIn('RESUME_EN_PLUS = False', code)
        self.assertIn('RESUME_KK_PLUS = False', code)
        self.assertIn("run_round3(['export'", code)


if __name__ == '__main__': unittest.main()
