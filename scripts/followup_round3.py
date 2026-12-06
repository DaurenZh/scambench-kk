"""Follow-up orchestration over an unchanged round-three Windows GPU bundle.

This helper installs nothing, changes no frozen scripts/data, and never selects
or evaluates a historical test. Its only inference exports are dev partitions.
"""
import hashlib
import inspect
import json
import math
import os
import pathlib
import tempfile
import zipfile

EXPECTED_PLAN_SHA256 = '1c75a09c4afb11b3aa0c1158ca59c72de6fccd85529ded465b1fd98e9ff9bc67'
CLASSES = ['LEGITIMATE', 'SUSPICIOUS', 'SCAM']
ENDPOINT_RUNS = ['data_base_s42', 'data_both_s42']
ADDITION_RUNS = ['data_en_plus_s42', 'data_kk_plus_s42']
DATA_RUNS = ['data_base_s42', 'data_en_plus_s42', 'data_kk_plus_s42', 'data_both_s42']


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def plan_entry(root, run_id):
    plan = load(pathlib.Path(root) / 'plan.json')
    matches = [entry for entry in plan['runs'] if entry['id'] == run_id]
    if len(matches) != 1 or run_id not in DATA_RUNS:
        raise ValueError('Select one of the four predeclared data-ablation runs')
    return matches[0]


def verify_completed_run(root, run_id):
    root = pathlib.Path(root).resolve(); entry = plan_entry(root, run_id)
    folder = root / 'round3_results' / run_id
    run = load(folder / 'run.json'); summary = load(folder / 'training_summary.json')
    if run.get('smoke') is not False or summary.get('completed') is not True:
        raise ValueError('Expected a completed full run: ' + run_id)
    if (entry.get('max_updates') != 1000 or run.get('max_updates') != 1000
            or summary.get('global_step') != 1000 or summary.get('actual_optimizer_updates', 1000) != 1000):
        raise ValueError('The follow-up expects the completed 1,000-update budget: ' + run_id)
    settings = ['model', 'model_revision', 'seed', 'target', 'variant', 'batch_size', 'accumulation',
                'optimizer', 'max_length', 'input_format', 'context_policy', 'window_overlap',
                'eval_every_updates', 'warmup_updates', 'learning_rate', 'early_stopping_patience']
    for key in settings:
        if run.get(key) != entry.get(key):
            raise ValueError('Recorded run differs from the frozen plan: ' + run_id + '/' + key)
    if run.get('classes') != CLASSES:
        raise ValueError('Unexpected class order: ' + run_id)
    dataset = root / 'datasets' / entry['dataset']
    if run.get('manifest_sha256') != sha(dataset / 'manifest.json'):
        raise ValueError('Dataset manifest differs from completed run: ' + run_id)
    checkpoint = str(summary.get('best_model_checkpoint', '')).replace('\\', '/').rstrip('/').split('/')[-1]
    if checkpoint not in {'checkpoint-250', 'checkpoint-500', 'checkpoint-750', 'checkpoint-1000'}:
        raise ValueError('Unexpected development-selected checkpoint: ' + run_id)
    return entry, run, summary


def verify_existing_bundle(root, expected_plan_sha256=EXPECTED_PLAN_SHA256):
    root = pathlib.Path(root).resolve()
    if sha(root / 'plan.json') != expected_plan_sha256:
        raise ValueError('This follow-up targets the original frozen 1,000-update plan; plan hash differs')
    checks = load(root / 'checksums.json')
    for name, digest in checks.items():
        path = (root / name).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError('Bundle checksum path escapes root')
        if sha(path) != digest:
            raise ValueError('Frozen bundle checksum differs: ' + name)
    for run_id in ENDPOINT_RUNS:
        verify_completed_run(root, run_id)
    print('Frozen plan verified. Base and expanded endpoint runs completed exactly 1,000 updates.')
    return load(root / 'plan.json')


def model_weights(folder):
    folder = pathlib.Path(folder)
    for name in ['model.safetensors', 'pytorch_model.bin']:
        path = folder / name
        if path.is_file():
            return path
    raise ValueError('Full saved model weights are needed for inference. Run this in the original Windows training folder: ' + str(folder))


def verify_dev_scores(root, run_id, path=None):
    root = pathlib.Path(root).resolve()
    entry, run, summary = verify_completed_run(root, run_id)
    path = pathlib.Path(path) if path is not None else root / 'round3_results' / run_id / 'dev_scores.json'
    if not path.is_file():
        raise ValueError('Existing score path is not a JSON file; preserve/inspect it before exporting: ' + str(path))
    out = load(path)
    if (out.get('manifest_sha256') != run['manifest_sha256'] or out.get('classes') != CLASSES
            or out.get('best_model_checkpoint') != summary['best_model_checkpoint']
            or out.get('model_weights_sha256') != sha(model_weights(root / 'round3_results' / run_id))):
        raise ValueError('Existing development scores do not match the selected model/data; file preserved: ' + str(path))
    if out.get('partition_selection') != 'dev_only' or set(out.get('partitions', {})) != {'dev_en', 'dev_silver'}:
        raise ValueError('Follow-up score files must contain development partitions only')
    for key, default in [('input_format', 'contents'), ('context_policy', 'head_tail'), ('window_overlap', 64)]:
        if out.get(key, default) != run.get(key, default):
            raise ValueError('Score preprocessing differs from saved model: ' + key)
    dataset = root / 'datasets' / entry['dataset']; manifest = load(dataset / 'manifest.json')
    for name in ['dev_en', 'dev_silver']:
        source = dataset / (name + '.jsonl')
        if sha(source) != manifest['sha256'][source.name]:
            raise ValueError('Development partition checksum differs: ' + name)
        references = [json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
        records = out['partitions'][name]
        index = {r['id']: r for r in records}
        if len(index) != len(records) or set(index) != {r['id'] for r in references}:
            raise ValueError('Development score IDs differ or repeat: ' + name)
        for row in references:
            record = index[row['id']]; values = record.get('logits', [])
            if (record.get('family') != row['family'] or record.get('label') != row['label']
                    or not isinstance(values, list) or len(values) != 3
                    or any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) for value in values)):
                raise ValueError('Development score targets/families/logits differ: ' + name)
    return out


def export_dev_scores(root, run_id, launcher=None):
    root = pathlib.Path(root).resolve()
    entry, _, _ = verify_completed_run(root, run_id)
    relative = pathlib.Path('round3_results') / run_id / 'dev_scores.json'; target = root / relative
    if target.exists():
        verify_dev_scores(root, run_id, target)
        print('Existing matching development scores retained:', relative)
        return target
    model_weights(root / 'round3_results' / run_id)
    if launcher is None:
        from gpu_launcher import run_logged
        launcher = run_logged
    # gpu_launcher treats a literal '--output' argument as an output DIRECTORY.
    # Equals form is required for this exporter, whose destination is a FILE.
    launcher('export_xlmr_scores.py', '--data', 'datasets/' + entry['dataset'],
             '--run', str(pathlib.Path('round3_results') / run_id), '--partitions', 'dev_only',
             '--output=' + str(relative), '--device', 'cuda', cwd=root)
    verify_dev_scores(root, run_id, target)
    return target


def run_addition(root, run_id, resume=False, runner_main=None):
    root = pathlib.Path(root).resolve()
    if run_id not in ADDITION_RUNS:
        raise ValueError('This follow-up trains only the two missing predeclared data additions')
    entry = plan_entry(root, run_id)
    if runner_main is None:
        from run_round3 import main as runner_main
    folder = root / 'round3_results' / run_id
    summary = folder / 'training_summary.json'
    if summary.exists() and load(summary).get('completed') is True:
        verify_completed_run(root, run_id)
        print('Completed experiment retained:', run_id)
        return 'already_completed'
    common = ['--bundle', str(root), '--run', run_id]
    if folder.exists():
        if not resume:
            raise ValueError('Existing interrupted/failed run preserved: ' + run_id
                             + '. Inspect its console.log and set this run\'s RESUME switch True; do not restart training.')
        runner_main(['resume', *common])
        verify_completed_run(root, run_id)
        return 'resumed'
    if resume:
        raise ValueError('No interrupted full-run folder exists to resume: ' + run_id)
    smoke = root / 'round3_smoke' / run_id
    if smoke.exists():
        if (not (smoke / 'training_summary.json').is_file()
                or load(smoke / 'training_summary.json').get('completed') is not True
                or not (smoke / 'run.json').is_file() or load(smoke / 'run.json').get('smoke') is not True):
            raise ValueError('Existing incomplete smoke was preserved; inspect it before choosing a fresh smoke destination: ' + run_id)
        smoke_run = load(smoke / 'run.json'); smoke_summary = load(smoke / 'training_summary.json')
        if (smoke_run.get('max_updates') != 2 or smoke_summary.get('global_step') != 2
                or smoke_run.get('manifest_sha256') != sha(root / 'datasets' / entry['dataset'] / 'manifest.json')
                or any(smoke_run.get(key) != entry.get(key) for key in
                       ['model', 'model_revision', 'seed', 'max_length', 'input_format', 'context_policy', 'window_overlap'])):
            raise ValueError('Existing smoke differs from this frozen run; it was preserved for inspection: ' + run_id)
        print('Completed smoke retained:', run_id)
    else:
        runner_main(['smoke', *common])
    # In-process orchestration: run_round3 starts exactly one training child.
    runner_main(['train', *common])
    verify_completed_run(root, run_id)
    return 'trained'


def append_dev_scores(root, archive_path=None):
    root = pathlib.Path(root).resolve()
    archive_path = pathlib.Path(archive_path) if archive_path is not None else root / 'round3_results.zip'
    additions = {}
    for run_id in DATA_RUNS:
        source = root / 'round3_results' / run_id / 'dev_scores.json'
        if source.exists():
            verify_dev_scores(root, run_id, source)
            additions[run_id + '/dev_scores.json'] = source
    if not additions:
        raise ValueError('No verified development score files exist to append')
    diagnostic = root / 'round3_results/dtype_diagnostic.json'
    if diagnostic.is_file():
        load(diagnostic)
        additions['dtype_diagnostic.json'] = diagnostic
    descriptor, temporary = tempfile.mkstemp(prefix='.' + archive_path.name + '.', suffix='.partial', dir=str(archive_path.parent))
    os.close(descriptor); temporary = pathlib.Path(temporary)
    try:
        with zipfile.ZipFile(archive_path) as original, zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as updated:
            names = original.namelist()
            if len(set(names)) != len(names):
                raise ValueError('Existing results ZIP has duplicate paths; regenerate it with run_round3 export')
            for info in original.infolist():
                data = original.read(info.filename)
                if info.filename in additions:
                    if hashlib.sha256(data).hexdigest() != sha(additions[info.filename]):
                        raise ValueError('ZIP contains different scores; regenerate the compact export first')
                    del additions[info.filename]
                updated.writestr(info, data)
            for name, source in additions.items():
                updated.write(source, name)
        os.replace(temporary, archive_path)
    finally:
        temporary.unlink(missing_ok=True)
    print('Return this compact results ZIP (development scores included; no weights):', archive_path)
    return archive_path


def dtype_diagnostic(torch_module):
    """Read-only capability report; do not alter the recorded training precision."""
    cuda = torch_module.cuda
    if not cuda.is_available():
        return {'cuda_available': False, 'native_bf16': 'not established'}
    report = {'cuda_available': True, 'gpu': cuda.get_device_name(0),
              'compute_capability': list(cuda.get_device_capability(0)),
              'native_bf16': 'not established'}
    method = cuda.is_bf16_supported
    try:
        parameters = inspect.signature(method).parameters
        if 'including_emulation' in parameters:
            report['native_bf16'] = bool(method(including_emulation=False))
            report['native_bf16_scope'] = 'PyTorch capability query with emulation excluded; not a precision benchmark'
        report['default_bf16_query'] = bool(method())
    except (TypeError, ValueError, RuntimeError) as exc:
        report['query_note'] = type(exc).__name__
    return report
