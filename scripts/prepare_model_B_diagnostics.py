"""Package inference-only Windows replay for the final B model and frozen cases."""
import hashlib
import json
import pathlib
import shutil
import zipfile
import nbformat as nb


def main():
 root=pathlib.Path(__file__).resolve().parents[1];out=root/'data/round2_B_diagnostics';out.mkdir(exist_ok=True)
 shutil.copy2(root/'scripts/export_xlmr_scores.py',out/'export_xlmr_scores.py')
 source=root/'data/conversation_demo_bundle/synthetic_conversations.json'
 shutil.copy2(source,out/source.name);digest=hashlib.sha256(source.read_bytes()).hexdigest()
 cells=[nb.v4.new_markdown_cell('''# Model B: frozen conversation diagnostics and score export
Extract these files **into the existing expanded training bundle folder** on Windows.
Select the **same CUDA environment used for experiment B**. No retraining or package installation.
This verifies saved benchmark predictions, exports development/test scores, and replays the original 27 authored cases at every prefix.
Expected labels are diagnostic intentions, not independently reviewed gold annotations. This notebook predicts risk only.
'''),nb.v4.new_code_cell(f'''import pathlib, sys, subprocess, json, hashlib, zipfile
ROOT = pathlib.Path.cwd()
RUN = pathlib.Path('round2_results/risk_mixed_expanded_budget8_seed42')
assert (ROOT/'manifest.json').exists(), 'Open from the original expanded bundle folder'
assert (RUN/'config.json').exists(), 'RUN must point to the full final model, not the results-only folder'
summary = json.loads((RUN/'training_summary.json').read_text(encoding='utf-8-sig'))
assert summary['completed'] is True
assert hashlib.sha256(pathlib.Path('synthetic_conversations.json').read_bytes()).hexdigest() == '{digest}'
print('Kernel:', sys.executable)
print('Selected model:', summary['best_model_checkpoint'])
'''),nb.v4.new_code_cell('''subprocess.run([sys.executable, '-u', 'export_xlmr_scores.py',
                '--data', '.', '--run', str(RUN), '--output', 'round2_B_xlmr_scores.json',
                '--cases', 'synthetic_conversations.json',
                '--case-output', 'round2_B_conversation_results.json'], check=True)
'''),nb.v4.new_code_cell('''scores = json.loads(pathlib.Path('round2_B_xlmr_scores.json').read_text())
cases = json.loads(pathlib.Path('round2_B_conversation_results.json').read_text())
assert len(cases['results']) == 27
assert cases['model_weights_sha256'] == scores['model_weights_sha256']
print('Partitions:', {k:len(v) for k,v in scores['partitions'].items()})
for case in cases['results']:
    print(case['id'], 'authored:', case['authored_expected_risk'], '| B:', case['final_risk'])
print('Open replay:', pathlib.Path('round2_B_conversation_results.html').resolve())
'''),nb.v4.new_code_cell('''archive = pathlib.Path('round2_B_diagnostics_results.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['round2_B_xlmr_scores.json', 'round2_B_conversation_results.json', 'round2_B_conversation_results.html']:
        z.write(name, name)
    z.write(RUN/'run.json', 'model_metadata/run.json')
    z.write(RUN/'training_summary.json', 'model_metadata/training_summary.json')
print('Return this ZIP:', archive.resolve())
''')]
 doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'name':'python3','display_name':'Python 3 (existing B CUDA environment)','language':'python'}})
 nb.validate(doc);nb.write(doc,out/'13_model_B_diagnostics.ipynb')
 (out/'START_HERE.txt').write_text('''1. Extract into the ORIGINAL expanded-data bundle folder on Windows, alongside manifest.json and train_transformer.py.
2. Open 13_model_B_diagnostics.ipynb in VS Code. Select the SAME CUDA kernel used for B.
3. Check RUN points to the full saved model; run all cells once.
4. Inspect round2_B_conversation_results.html for all per-turn predictions.
5. Return round2_B_diagnostics_results.zip. Do not send weights or retrain.
Keep the frozen case text unchanged. This is a diagnostic replay, not a new accuracy benchmark.
''')
 checksums={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='checksums.json'}
 (out/'checksums.json').write_text(json.dumps(checksums,indent=2))
 archive=out.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.is_file():z.write(p,p.name)
 print('Transfer:',archive,'KB:',round(archive.stat().st_size/1000,1))


if __name__=='__main__':main()
