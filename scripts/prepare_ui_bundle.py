"""Build a self-contained portable CPU UI; optionally use external XLM-R weights."""
import hashlib
import json
import pathlib
import shutil
import zipfile

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'data/ui_demo_bundle';out.mkdir(exist_ok=True)
    paths=['demo/server.py','demo/web/index.html','demo/web/app.css','demo/web/app.js',
           'scripts/live_risk_demo.py','scripts/portable_text_model.py','scripts/portable_risk_model.py','scripts/train_transformer.py',
           'models/tfidf_expanded/metadata.json','models/tfidf_expanded/vocabulary.json','models/tfidf_expanded/parameters.npz','models/tfidf_expanded/MODEL_CARD.txt',
           'requirements/live-cpu.txt','reports/DATASET_MODEL_CARD.txt']
    for name in paths:
        target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,target)
    (out/'START_HERE.txt').write_text('''LOCAL CONVERSATION RISK UI — no training required

WINDOWS / VS CODE
1. Extract the ZIP. Open this folder in VS Code, then open a terminal here.
2. CPU option: use Python 3.11; run:
   py -3.11 -m venv .venv
   .venv\\Scripts\\python.exe -m pip install -r requirements/live-cpu.txt
   .venv\\Scripts\\python.exe demo/server.py --open
   This loads the included expanded word TF-IDF baseline, not XLM-R B.
3. XLM-R B option: activate your EXISTING working CUDA environment instead.
   python demo/server.py --backend xlmr --model "C:\\path\\to\\risk_mixed_expanded_budget8_seed42" --device cuda --open
   Select the complete final model folder, containing weights, tokenizer,
   run.json and training_summary.json. No retraining or replacement CUDA install.
4. The page is http://127.0.0.1:8765 . Verify the active model badge.
   Try an example, add conversation turns, inspect scores and model inputs.
   Ctrl+C stops the server. --port 8766 selects another port if needed.
5. CLI remains available:
   python scripts/live_risk_demo.py predict --interactive
   For B add --backend xlmr --model "<complete B model folder>" --device cuda.
   Existing project notebooks remain usable in their original bundles.

Scores are uncalibrated; this UI classifies risk and does not execute actions.
CPU browser behavior was tested locally; B CUDA browser execution needs rehearsal.
See reports/DATASET_MODEL_CARD.txt for licensing and evaluation limitations.
''',encoding='utf-8')
    manifest={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*') if p.is_file() and p.name!='checksums.json'}
    (out/'checksums.json').write_text(json.dumps(manifest,indent=2))
    with zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.rglob('*')):
            if path.is_file():archive.write(path,path.relative_to(out))
    print(out.with_suffix('.zip'))


if __name__=='__main__':main()
