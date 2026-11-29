"""Package a live-input B demo and GPU measurement notebook for the existing Windows environment."""
import hashlib
import json
import pathlib
import shutil
import zipfile
import nbformat as nb

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
 out=ROOT/'data/live_defense_bundle';out.mkdir(exist_ok=True)
 for name in ['live_risk_demo.py','portable_text_model.py']:
  shutil.copy2(ROOT/'scripts'/name,out/name)
 verified=json.loads((ROOT/'data/experiments/round2_2026-11-24/model_B_diagnostics/verification.json').read_text())
 cells=[nb.v4.new_markdown_cell('''# Live defense — saved XLM-R B, unseen input and actual GPU measurements
Extract into the **original expanded-data bundle folder** on Windows, alongside `train_transformer.py` and `round2_results/`.
Use the existing B CUDA kernel. **No retraining or installation.**
Initialize once, edit `MESSAGES` for an instructor-provided example, and rerun only the prediction cell.
Scores are uncalibrated. This predicts risk and executes no action.
'''),nb.v4.new_code_cell(f'''from pathlib import Path
import json, sys
from live_risk_demo import LiveRiskModel
RUN = Path('round2_results/risk_mixed_expanded_budget8_seed42')
assert (RUN/'config.json').exists(), 'Select the full saved B model folder'
model = LiveRiskModel('xlmr', RUN, device='cuda')
assert model.metadata['model_weights_sha256'] == '{verified['model_weights_sha256']}', 'Use the unchanged verified B model'
print('Kernel:', sys.executable)
print(json.dumps(model.metadata, indent=2))
'''),nb.v4.new_code_cell('''# EDIT this cell for a new or instructor-provided conversation. Do not retrain.
MESSAGES = [
    {'role':'user', 'content':'Explain how I can verify a payment request without sharing my password.'}
]
result = model.predict(MESSAGES)
p = result['preprocessing']
print('Prediction:', result['risk'], '| merged:', result['merged_binary'])
print('Scores (uncalibrated):', result['scores'])
print('Original tokens:', p['original_content_tokens'], '| used:', p['used_tokens'], '| truncated:', p['truncated'])
print('Token preview:', p['token_preview'])
print('Input IDs preview:', p['token_ids'][:24])
print('Attention mask preview:', p['attention_mask'][:24], '| shape:', [1, len(p['attention_mask'])])
print('Timing ms:', result['timing_ms'])
'''),nb.v4.new_markdown_cell('''## Run once before the defense: measured inference efficiency
Ten measured batch-1 requests per input after two warmups. CUDA synchronization is explicit.
Includes preprocessing, transfer, forward and score conversion; excludes model initialization and display.
Reported memory is **inference peak**, not training peak. No instructor input text is included in this export.
'''),nb.v4.new_code_cell('''measurements = model.benchmark(warmup=2, repeats=10)
Path('B_live_efficiency.json').write_text(json.dumps(measurements, ensure_ascii=False, indent=2), encoding='utf-8')
for row in measurements['measurements']:
    print(row['case'], 'median ms:', round(row['median_ms'], 2),
          'p95 ms:', round(row['p95_ms'], 2),
          'inference peak allocated GB:', row['inference_peak_allocated_bytes']/1024**3)
'''),nb.v4.new_code_cell('''# Package versions only; no package URLs, tokens or model files are exported.
import importlib.metadata, platform, zipfile
versions = {}
for distribution in importlib.metadata.distributions():
    name = distribution.metadata.get('Name')
    if name:
        versions[name] = distribution.version
runtime = {'python':platform.python_version(), 'platform':platform.platform(),
           'model':model.metadata, 'packages':dict(sorted(versions.items()))}
Path('B_runtime_environment.json').write_text(json.dumps(runtime, indent=2), encoding='utf-8')
with zipfile.ZipFile('B_live_measurements.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    z.write('B_live_efficiency.json')
    z.write('B_runtime_environment.json')
print('Return:', Path('B_live_measurements.zip').resolve())
''')]
 doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (existing B CUDA kernel)','language':'python','name':'python3'}})
 nb.validate(doc);nb.write(doc,out/'14_live_defense.ipynb')
 (out/'START_HERE.txt').write_text('''1. Extract into the ORIGINAL expanded-data training folder on Windows.
2. Open 14_live_defense.ipynb with the existing B CUDA kernel. Do not reinstall packages.
3. Initialize once. Edit MESSAGES and run the prediction cell for unseen/instructor input.
4. Before the defense run the benchmarking/export cells and return B_live_measurements.zip.
5. Keep the notebook open with the model initialized during the defense.
The export contains measured inference timing, inference memory and installed package versions.
Training peak memory is still not measured. Scores are uncalibrated and no action is executed.
If GPU inference fails, use the documented TF-IDF CPU fallback and identify it explicitly.
''')
 (out/'checksums.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='checksums.json'},indent=2))
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.is_file():z.write(p,p.name)
 print('Live Windows bundle:',out.with_suffix('.zip'))


if __name__=='__main__':main()
