"""Package the verified saved Model B for inference on another machine.

Standard library only: this script never loads model weights into PyTorch,
installs dependencies, or starts training. Transfer files are whitelisted.
"""
import argparse
import hashlib
import json
import os
import pathlib
import tempfile
import zipfile


EXPECTED_IDENTITY = {
    'model_weights_sha256': '842a7542da824dad24af7baeeeebf92aca8dc4ab9266dbd2fcd99e9de385827f',
    'manifest_sha256': '7c23fa4dbf934b7b50354dd7ea131feadc8f60360d634922daa54b9f73412865',
    'classes': ['LEGITIMATE', 'SUSPICIOUS', 'SCAM'],
    'max_length': 256,
    'best_checkpoint': 'checkpoint-2508',
}
SCHEMA = 'scambench-model-b-transfer-v1'
MANIFEST_NAME = 'MODEL_B_TRANSFER.json'
RUN_NAME = 'risk_mixed_expanded_budget8_seed42'
ALLOWED_FILES = {
    'model.safetensors', 'config.json', 'run.json', 'training_summary.json',
    'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
    'sentencepiece.bpe.model', 'added_tokens.json',
}
REQUIRED_FILES = {'model.safetensors', 'config.json', 'run.json',
                  'training_summary.json', 'tokenizer_config.json', 'tokenizer.json'}
CHUNK_SIZE = 1024 * 1024


def sha256(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    with pathlib.Path(path).open(encoding='utf-8-sig') as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object: ' + str(path))
    return value


def checkpoint_name(value):
    if not isinstance(value, str):
        raise ValueError('Missing best-model checkpoint identity')
    return value.replace('\\', '/').rstrip('/').split('/')[-1]


def validate_metadata(run, summary, config, expected_identity=EXPECTED_IDENTITY):
    if (run.get('target') != 'risk' or run.get('variant') != 'mixed'
            or run.get('model') != 'FacebookAI/xlm-roberta-base'
            or run.get('smoke') is not False or summary.get('completed') is not True):
        raise ValueError('Select the completed full Model B risk run, not smoke/results-only artifacts')
    for name in ['classes', 'max_length', 'manifest_sha256']:
        if run.get(name) != expected_identity[name]:
            raise ValueError('Model B identity mismatch: ' + name)
    if checkpoint_name(summary.get('best_model_checkpoint')) != expected_identity['best_checkpoint']:
        raise ValueError('Model B identity mismatch: best checkpoint')
    if (run.get('input_format', 'contents') != 'contents'
            or run.get('context_policy', 'head_tail') != 'head_tail'
            or run.get('truncation_policy', 'head+tail') != 'head+tail'):
        raise ValueError('Recorded Model B uses contents and head+tail preprocessing')
    if config.get('model_type') != 'xlm-roberta':
        raise ValueError('Model B config must describe XLM-R')
    classes = expected_identity['classes']
    if 'num_labels' in config and config['num_labels'] != len(classes):
        raise ValueError('Model B config class count differs')
    expected_ids = {str(i): label for i, label in enumerate(classes)}
    if 'id2label' in config and config['id2label'] != expected_ids:
        raise ValueError('Model B config class order differs')
    if 'label2id' in config and config['label2id'] != {label: i for i, label in enumerate(classes)}:
        raise ValueError('Model B config label IDs differ')


def validate_model_folder(folder, expected_identity=EXPECTED_IDENTITY):
    """Verify metadata, required local assets and the recorded exact weight hash.

    expected_identity is injectable for tiny unit fixtures only. The CLI never
    exposes identity overrides and always requires the recorded real B hash.
    Returns a portable transfer manifest with hashes for whitelisted files.
    """
    folder = pathlib.Path(folder).expanduser()
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError('Choose a real directory containing the complete saved Model B')
    files = {}
    for name in sorted(ALLOWED_FILES):
        path = folder / name
        if path.is_symlink():
            raise ValueError('Transfer assets must be regular local files: ' + name)
        if path.exists():
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError('Transfer asset is empty or not a file: ' + name)
            files[name] = path
    missing = REQUIRED_FILES - set(files)
    if missing:
        raise ValueError('Incomplete final model folder; missing: ' + ', '.join(sorted(missing))
                         + '. Results-only ZIPs and checkpoint folders are insufficient.')
    run = load_json(files['run.json'])
    summary = load_json(files['training_summary.json'])
    config = load_json(files['config.json'])
    validate_metadata(run, summary, config, expected_identity)
    hashes = {name: {'sha256': sha256(path), 'bytes': path.stat().st_size}
              for name, path in files.items()}
    if hashes['model.safetensors']['sha256'] != expected_identity['model_weights_sha256']:
        raise ValueError('Model B identity mismatch: model.safetensors SHA-256 differs from the verified B weights')
    return {'schema': SCHEMA, 'identity': dict(expected_identity),
            'source_run_name': folder.name, 'files': hashes,
            'total_uncompressed_bytes': sum(record['bytes'] for record in hashes.values()),
            'purpose': 'inference-only; no optimizer state or checkpoint subdirectories',
            'input_format': 'contents', 'context_policy': 'head_tail',
            'selected_checkpoint': expected_identity['best_checkpoint']}


def discover_model_folders(search_root):
    """Find plausible full B folders using JSON metadata; never load any weights."""
    root = pathlib.Path(search_root).expanduser()
    if not root.is_dir():
        raise ValueError('Search root is not a directory: ' + str(root))
    candidates = []
    skip = {'.git', '.venv', 'venv', '__pycache__', 'node_modules'}
    for directory, children, names in os.walk(root, followlinks=False):
        current = pathlib.Path(directory)
        children[:] = sorted(name for name in children
                             if name not in skip and not name.startswith('checkpoint-')
                             and not (current / name).is_symlink())
        if not REQUIRED_FILES <= set(names):
            continue
        try:
            run = load_json(current / 'run.json')
            summary = load_json(current / 'training_summary.json')
            config = load_json(current / 'config.json')
            validate_metadata(run, summary, config)
            recorded_name = str(run.get('output', '')).replace('\\', '/').rstrip('/').split('/')[-1]
            if recorded_name == RUN_NAME:
                candidates.append(current)
                children[:] = []
        except (OSError, ValueError):
            continue
    return sorted(candidates)


def package_model(folder, destination, expected_identity=EXPECTED_IDENTITY):
    """Build a verified ZIP and publish it atomically without overwriting a file."""
    destination = pathlib.Path(destination).expanduser()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Choose a new ZIP filename; destination already exists: ' + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    folder = pathlib.Path(folder).expanduser()
    manifest = validate_model_folder(folder, expected_identity)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + destination.name + '.', suffix='.partial',
                                             dir=str(destination.parent))
    os.close(descriptor)
    temporary = pathlib.Path(temporary)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as archive:
            for name, expected in manifest['files'].items():
                digest = hashlib.sha256(); size = 0
                path = folder / name
                if path.is_symlink():
                    raise ValueError('Source asset changed into a symlink: ' + name)
                # Hash exactly the bytes written, detecting changes after the
                # initial validation and avoiding a false verified manifest.
                with path.open('rb') as source, archive.open(name, 'w', force_zip64=True) as target:
                    for chunk in iter(lambda: source.read(CHUNK_SIZE), b''):
                        target.write(chunk); digest.update(chunk); size += len(chunk)
                if digest.hexdigest() != expected['sha256'] or size != expected['bytes']:
                    raise ValueError('Source asset changed during packaging: ' + name)
            archive.writestr(MANIFEST_NAME, json.dumps(manifest, indent=2, ensure_ascii=False))
        with temporary.open('rb+') as stream:
            os.fsync(stream.fileno())
        try:
            # Atomic creation refuses any concurrently created destination. A
            # plain os.replace would overwrite it despite the earlier check.
            os.link(temporary, destination)
        except FileExistsError:
            raise FileExistsError('Destination appeared during packaging; existing ZIP was preserved')
        except OSError as exc:
            raise OSError('Could not atomically publish the ZIP. Choose a local NTFS/APFS/ext4 output folder '
                          'with hard-link support; no complete ZIP was published.') from exc
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--model', type=pathlib.Path, help='Complete final B model folder on Windows')
    source.add_argument('--search-root', type=pathlib.Path,
                        help='Search under this folder for the complete B run; multiple matches require --model')
    parser.add_argument('--output', type=pathlib.Path, default=pathlib.Path('model_B_inference.zip'))
    parser.add_argument('--locate-only', action='store_true',
                        help='Print metadata-matching candidates only; weight identity is checked during packaging')
    return parser


def main():
    parser = argument_parser(); args = parser.parse_args()
    try:
        if args.search_root is not None:
            candidates = discover_model_folders(args.search_root)
            if args.locate_only:
                print('Metadata-matching candidates (weight hashes not yet verified):')
                for folder in candidates: print(folder.resolve())
                if not candidates: raise ValueError('No complete B model folder found under the search root')
                return
            if len(candidates) != 1:
                locations = '\n'.join(str(path.resolve()) for path in candidates)
                raise ValueError('Expected one full B folder; found ' + str(len(candidates))
                                 + '. Use --model to select explicitly.\n' + locations)
            folder = candidates[0]
        else:
            folder = args.model
            if args.locate_only:
                raise ValueError('--locate-only requires --search-root')
        print('Verifying Model B and packaging inference assets from:', folder, flush=True)
        manifest = package_model(folder, args.output)
        print('Verified B weights:', manifest['identity']['model_weights_sha256'])
        print('Created:', args.output.resolve())
        print('Files:', len(manifest['files']), '| Uncompressed bytes:', manifest['total_uncompressed_bytes'])
        print('Copy this ZIP to the Mac; original Windows weights and checkpoints are unchanged.')
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.exit(1, 'Error: ' + str(exc) + '\n')


if __name__ == '__main__':
    main()
