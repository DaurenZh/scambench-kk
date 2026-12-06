"""Package additive follow-up tools without changing the frozen GPU bundle."""
import argparse
import hashlib
import json
import pathlib
import shutil
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]


def notebook(out):
    import nbformat as nb
    cells = [nb.v4.new_markdown_cell('''# Round 3 follow-up: development scores and the two missing data ablations
Extract these **new files into the existing Windows round-three bundle root**. Keep the existing CUDA kernel and frozen scripts/data.
No installation, test-evaluation or weight-transfer cell is included. First export the completed base/both development logits; then run the English-only and Kazakh-only additions.
The two completed endpoints each took about 88 minutes on the GTX 1650 Ti. Budget roughly three hours for two more runs plus smoke/export, with no runtime guarantee.
'''), nb.v4.new_code_cell('''import pathlib, sys, json, hashlib
ROOT = pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open from the ORIGINAL extracted round-three bundle root'
followup_checks = json.loads((ROOT/'FOLLOWUP_CHECKSUMS.json').read_text())
for name, digest in followup_checks['files'].items():
    if name.endswith('.ipynb'):
        continue  # Notebook outputs/cell execution metadata change when saved.
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
from followup_round3 import (verify_existing_bundle, export_dev_scores, run_addition,
                             append_dev_scores, dtype_diagnostic, DATA_RUNS)
from run_round3 import main as run_round3
verify_existing_bundle(ROOT)
print('Python:', sys.executable)
'''), nb.v4.new_code_cell('''# Read-only GPU capability information; does not change training precision/settings.
import torch
assert torch.cuda.is_available(), 'Select the existing working CUDA environment'
info = dtype_diagnostic(torch)
print(json.dumps(info, indent=2))
(ROOT/'round3_results/dtype_diagnostic.json').write_text(json.dumps(info, indent=2))
'''), nb.v4.new_markdown_cell('''## Export completed endpoint development scores — inference only
Each export reads dev English and dev silver only, checks the selected checkpoint and weight fingerprint, and saves `round3_results/<run>/dev_scores.json`.
An existing file is retained only after full identity/ID/label/score validation. An incompatible file is preserved and raises an error. No test score is exported.
'''), nb.v4.new_code_cell('''# Keep complete saved model folders on Windows. Results-only return ZIPs lack weights.
for run_id in ['data_base_s42', 'data_both_s42']:
    export_dev_scores(ROOT, run_id)
'''), nb.v4.new_markdown_cell('''## English-only addition — separate controlled run
Leave the resume switch False for a fresh run. A successful smoke precedes full training. Completed experiments are skipped; existing interrupted runs require their explicit resume switch. Inspect console.log before resuming.
'''), nb.v4.new_code_cell('''RESUME_EN_PLUS = False
run_addition(ROOT, 'data_en_plus_s42', resume=RESUME_EN_PLUS, runner_main=run_round3)
'''), nb.v4.new_markdown_cell('''## Kazakh-only addition — separate controlled run
This uses the already frozen plan and 1,000-update schedule. It does not continue either completed endpoint model.
'''), nb.v4.new_code_cell('''RESUME_KK_PLUS = False
run_addition(ROOT, 'data_kk_plus_s42', resume=RESUME_KK_PLUS, runner_main=run_round3)
'''), nb.v4.new_code_cell('''# Export every completed full run. Matching endpoint exports are reused.
EXPORT_ALL_COMPLETED = True
if EXPORT_ALL_COMPLETED:
    for run_id in DATA_RUNS:
        summary = ROOT/'round3_results'/run_id/'training_summary.json'
        if summary.is_file() and json.loads(summary.read_text()).get('completed') is True:
            export_dev_scores(ROOT, run_id)
'''), nb.v4.new_code_cell('''# Compact artifacts only: existing export, then verified development logits added once.
# The helper does not include model weights or raw conversation text.
run_round3(['export', '--bundle', str(ROOT)])
append_dev_scores(ROOT)
''')]
    document = nb.v4.new_notebook(cells=cells, metadata={'kernelspec': {
        'display_name': 'Python 3 (existing CUDA kernel)', 'language': 'python', 'name': 'python3'}})
    nb.validate(document)
    nb.write(document, pathlib.Path(out) / '16_round3_followup.ipynb')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=pathlib.Path, default=ROOT/'data/round3_followup_tools')
    args = parser.parse_args(argv); out = args.out
    if out.exists() or out.with_suffix('.zip').exists():
        raise ValueError('Choose a fresh follow-up output folder; existing transfer files are preserved')
    out.mkdir(parents=True)
    shutil.copy2(ROOT/'scripts/followup_round3.py', out/'followup_round3.py')
    notebook(out)
    (out/'FOLLOWUP_START_HERE.txt').write_text('''ROUND 3 FOLLOW-UP — EXISTING WINDOWS CUDA ENVIRONMENT

1. Extract these FOUR new files into the EXISTING round3_gpu_bundle folder.
   plan.json, run_round3.py, datasets/ and round3_results/ must already be there.
   This package does not overwrite frozen source files, data or checksums.json.
2. Open 16_round3_followup.ipynb in VS Code. Select your working CUDA Python kernel.
   Run the verification cell. It requires the original frozen plan and both completed
   data_base_s42/data_both_s42 experiments at exactly 1,000 updates.
3. Run the read-only GPU dtype diagnostic. It changes no precision settings.
4. Export development logits for the two completed models. This is inference only.
   Complete saved model weights stay on Windows; no weights are put in the return ZIP.
   Existing matching dev_scores.json is reused. A mismatched existing file is preserved
   with an error; inspect it rather than deleting/retraining model folders.
5. Run the English-only addition cell, then the Kazakh-only addition cell.
   Each performs a fresh two-update smoke before the full fixed-budget experiment.
   Completed experiments are skipped. Existing failed/interrupted folders require
   RESUME_EN_PLUS=True or RESUME_KK_PLUS=True after inspecting that run's console.log.
   Never resume a smoke checkpoint as a full experiment or change the frozen plan.
6. Keep EXPORT_ALL_COMPLETED=True to include dev logits for all four completed runs.
7. Run the final cell and return round3_results.zip. Development scores are inserted
   without duplicate paths. No historical test evaluation or threshold tuning occurs.

Measured endpoint training times were 88.25 and 87.90 minutes on the GTX 1650 Ti.
Allow roughly three hours for the two new runs, plus smoke/inference/export; actual
runtime can differ. Keep the laptop powered and do not close the running kernel.
No new dependency installation or retraining of completed endpoint models is needed.
''', encoding='utf-8')
    files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out/'FOLLOWUP_CHECKSUMS.json').write_text(json.dumps({'files': files}, indent=2))
    with zipfile.ZipFile(out.with_suffix('.zip'), 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            archive.write(path, path.name)
    print('Additive follow-up tools:', out.with_suffix('.zip'))


if __name__ == '__main__':
    main()
