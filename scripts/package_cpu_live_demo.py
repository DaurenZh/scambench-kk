"""Package the tested CPU baseline fallback without training data or torch."""
import hashlib
import json
import pathlib
import shutil
import zipfile
import nbformat as nb


def main():
 root=pathlib.Path(__file__).resolve().parents[1];out=root/'data/live_defense_cpu';out.mkdir(exist_ok=True)
 for name in ['live_risk_demo.py','portable_text_model.py','train_transformer.py']:
  shutil.copy2(root/'scripts'/name,out/name)
 shutil.copy2(root/'data/experiments/round2_2026-11-24/live_demo/expanded_tfidf.joblib',out/'expanded_tfidf.joblib')
 shutil.copy2(root/'requirements/live-cpu.txt',out/'requirements.txt')
 shutil.copy2(root/'reports/DATASET_MODEL_CARD.txt',out/'DATASET_MODEL_CARD.txt')
 cells=[nb.v4.new_markdown_cell('# CPU live fallback — expanded word TF-IDF\nThis is the baseline, not XLM-R B. Scores are uncalibrated and no action is executed. Use the pinned CPU dependencies and load only this locally generated artifact.'),
  nb.v4.new_code_cell("from live_risk_demo import LiveRiskModel\nmodel = LiveRiskModel('tfidf', 'expanded_tfidf.joblib')\nprint(model.metadata)"),
  nb.v4.new_code_cell("# Edit for an instructor-provided example. No retraining.\nMESSAGES = [{'role':'user','content':'Please explain how to check an invoice before paying.'}]\nresult = model.predict(MESSAGES)\nprint(result)" )]
 doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (CPU baseline)','language':'python','name':'python3'}})
 nb.validate(doc);nb.write(doc,out/'live_cpu_demo.ipynb')
 (out/'START_HERE.txt').write_text('''CPU FALLBACK — THIS IS THE EXPANDED WORD TF-IDF BASELINE, NOT XLM-R B
Use a CPU Python environment with: python -m pip install -r requirements.txt
Run: python live_risk_demo.py predict --model expanded_tfidf.joblib --interactive
Or open live_cpu_demo.ipynb and edit MESSAGES. :reset starts a new CLI conversation.
No original training dataset or CUDA installation is needed for inference.
This artifact was generated locally and reproduces all 600 saved expanded-baseline labels.
Normalized scores are not calibrated probabilities. Keep the model identity visible.
Upstream dataset card: https://huggingface.co/datasets/shaw/scambench-training ; CC BY-SA 4.0.
See DATASET_MODEL_CARD.txt for transformation/review limitations and source attribution.
''')
 (out/'checksums.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file() and p.name!='checksums.json'},indent=2))
 with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for p in out.iterdir():
   if p.is_file():z.write(p,p.name)
 print('CPU fallback:',out.with_suffix('.zip'))


if __name__=='__main__':main()
