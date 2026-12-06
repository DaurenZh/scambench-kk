"""Verify inference-only Model B transfers using tiny non-executable fixtures."""
import contextlib
import copy
import hashlib
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock
import zipfile

import package_model_B as package


def fixture(folder):
    folder = pathlib.Path(folder); folder.mkdir(parents=True, exist_ok=True)
    weights = b'tiny fixture weights, never loaded or represented as real Model B'
    identity = copy.deepcopy(package.EXPECTED_IDENTITY)
    identity['model_weights_sha256'] = hashlib.sha256(weights).hexdigest()
    run = {'target': 'risk', 'variant': 'mixed', 'model': 'FacebookAI/xlm-roberta-base',
           'smoke': False, 'classes': identity['classes'], 'max_length': identity['max_length'],
           'manifest_sha256': identity['manifest_sha256'],
           'output': 'round2_results/' + package.RUN_NAME}
    summary = {'completed': True, 'best_model_checkpoint':
               'round2_results\\' + package.RUN_NAME + '\\checkpoint-2508'}
    config = {'model_type': 'xlm-roberta',
              'id2label': {str(i): label for i, label in enumerate(identity['classes'])}}
    for name, value in [('run.json', run), ('training_summary.json', summary), ('config.json', config),
                        ('tokenizer_config.json', {'tokenizer_class': 'XLMRobertaTokenizer'}),
                        ('tokenizer.json', {'fixture': True})]:
        (folder / name).write_text(json.dumps(value), encoding='utf-8')
    (folder / 'model.safetensors').write_bytes(weights)
    return identity


class PackageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.model = self.root / package.RUN_NAME
        self.identity = fixture(self.model)
        self.output = self.root / 'model_B_inference.zip'
    def tearDown(self):
        self.temp.cleanup()
    def test_package_contains_only_whitelisted_root_assets_and_verified_manifest(self):
        (self.model / 'optimizer.pt').write_bytes(b'optimizer excluded')
        (self.model / 'training_args.bin').write_bytes(b'pickle excluded')
        (self.model / 'checkpoint-2508').mkdir()
        (self.model / 'checkpoint-2508' / 'model.safetensors').write_bytes(b'checkpoint excluded')
        (self.model / 'console.log').write_text('unnecessary source text excluded')
        manifest = package.package_model(self.model, self.output, self.identity)
        with zipfile.ZipFile(self.output) as archive:
            names = set(archive.namelist())
            self.assertEqual(names, package.REQUIRED_FILES | {package.MANIFEST_NAME})
            self.assertIsNone(archive.testzip())
            self.assertEqual(json.loads(archive.read(package.MANIFEST_NAME)), manifest)
            for name, record in manifest['files'].items():
                data = archive.read(name)
                self.assertEqual(hashlib.sha256(data).hexdigest(), record['sha256'])
                self.assertEqual(len(data), record['bytes'])
        self.assertEqual(manifest['schema'], package.SCHEMA)
        self.assertEqual(manifest['identity'], self.identity)
        self.assertEqual(manifest['total_uncompressed_bytes'],
                         sum(r['bytes'] for r in manifest['files'].values()))
    def test_real_identity_default_rejects_fixture_and_cli_has_no_override(self):
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            package.package_model(self.model, self.output)
        self.assertFalse(self.output.exists())
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                package.argument_parser().parse_args(['--model', str(self.model), '--model-weights-sha256', 'fake'])
    def test_incomplete_or_slow_tokenizer_only_folder_is_rejected(self):
        (self.model / 'tokenizer.json').unlink()
        (self.model / 'sentencepiece.bpe.model').write_bytes(b'fixture slow tokenizer')
        with self.assertRaisesRegex(ValueError, 'tokenizer.json'):
            package.validate_model_folder(self.model, self.identity)
        (self.model / 'tokenizer.json').write_text('{}')
        (self.model / 'model.safetensors').unlink()
        with self.assertRaisesRegex(ValueError, 'model.safetensors'):
            package.validate_model_folder(self.model, self.identity)
    def test_wrong_metadata_cannot_be_packaged_even_with_matching_weights(self):
        changes = [('run.json', 'smoke', True), ('run.json', 'max_length', 512),
                   ('run.json', 'manifest_sha256', '0' * 64),
                   ('run.json', 'classes', ['SCAM', 'SUSPICIOUS', 'LEGITIMATE']),
                   ('run.json', 'input_format', 'role_tags'),
                   ('training_summary.json', 'completed', False),
                   ('training_summary.json', 'best_model_checkpoint', 'checkpoint-1844'),
                   ('config.json', 'id2label', {'0': 'SCAM', '1': 'SUSPICIOUS', '2': 'LEGITIMATE'})]
        for name, key, value in changes:
            path = self.model / name; original = path.read_bytes()
            content = json.loads(original); content[key] = value; path.write_text(json.dumps(content))
            with self.assertRaises(ValueError, msg=name + ':' + key):
                package.validate_model_folder(self.model, self.identity)
            path.write_bytes(original)
    def test_existing_destination_is_preserved(self):
        self.output.write_bytes(b'prior result')
        with self.assertRaises(FileExistsError):
            package.package_model(self.model, self.output, self.identity)
        self.assertEqual(self.output.read_bytes(), b'prior result')
    def test_interrupted_archive_write_leaves_no_false_complete_or_partial_file(self):
        with mock.patch.object(zipfile.ZipFile, 'open', side_effect=OSError('simulated interruption')):
            with self.assertRaisesRegex(OSError, 'interruption'):
                package.package_model(self.model, self.output, self.identity)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob('*.partial')), [])
    def test_source_mutation_is_detected_after_initial_validation(self):
        original = package.validate_model_folder
        def changed(folder, expected_identity):
            manifest = original(folder, expected_identity)
            (pathlib.Path(folder) / 'tokenizer.json').write_text('{"changed":true}')
            return manifest
        with mock.patch.object(package, 'validate_model_folder', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'changed during packaging'):
                package.package_model(self.model, self.output, self.identity)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob('*.partial')), [])
    def test_concurrent_destination_creation_is_never_overwritten(self):
        original = package.os.link
        def destination_appears(source, destination):
            pathlib.Path(destination).write_bytes(b'created concurrently')
            return original(source, destination)
        with mock.patch.object(package.os, 'link', side_effect=destination_appears):
            with self.assertRaises(FileExistsError):
                package.package_model(self.model, self.output, self.identity)
        self.assertEqual(self.output.read_bytes(), b'created concurrently')
        self.assertEqual(list(self.root.glob('*.partial')), [])
    def test_discovery_finds_full_run_not_results_or_checkpoint_copies(self):
        checkpoint = self.root / 'checkpoint-2508'
        fixture(checkpoint)
        returned = self.root / 'results_only'
        fixture(returned)
        (returned / 'model.safetensors').unlink()
        # Discovery inspects metadata; exact weights remain a separate mandatory check.
        self.assertEqual(package.discover_model_folders(self.root), [self.model])
    def test_symlink_asset_is_rejected(self):
        target = self.root / 'outside-tokenizer.json'; target.write_text('{}')
        tokenizer = self.model / 'tokenizer.json'; tokenizer.unlink()
        try:
            tokenizer.symlink_to(target)
        except OSError:
            self.skipTest('File symlinks unavailable in this environment')
        with self.assertRaisesRegex(ValueError, 'regular local files'):
            package.validate_model_folder(self.model, self.identity)


if __name__ == '__main__':
    unittest.main()
