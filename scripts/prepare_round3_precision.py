"""Build additive Windows precision-audit tools without touching frozen bundles."""
import argparse
import hashlib
import json
import pathlib
import shutil
import zipfile

ROOT=pathlib.Path(__file__).resolve().parents[1]
PLAN_SHA='1c75a09c4afb11b3aa0c1158ca59c72de6fccd85529ded465b1fd98e9ff9bc67'


def notebook():
 def markdown(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}
 def code(text):return {'cell_type':'code','metadata':{},'source':text.splitlines(keepends=True),'execution_count':None,'outputs':[]}
 return {'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3 (existing CUDA kernel)','language':'python','name':'python3'}},'cells':[
  markdown('''# Round 3 — inference-only FP32/BF16 precision audit
Extract these additive files into the ORIGINAL round-three bundle on Windows.
Keep its scripts, plan, checksums, datasets and completed final models unchanged.
Use the existing working CUDA kernel. No installation or training is performed.
The same four saved 1,000-update models are compared on DEVELOPMENT only.
FP32 weights remain FP32; explicit BF16 autocast aims to reproduce Trainer-style
validation. BF16 execution does not imply native BF16 acceleration on the 1650 Ti.
Both matches and mismatches are retained. Do not choose another training run first.
'''),
  code('''import pathlib,sys,json,hashlib
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').is_file(), 'Open from the ORIGINAL extracted round-three bundle'
assert hashlib.sha256((ROOT/'plan.json').read_bytes()).hexdigest()=='PLAN_SHA', 'Wrong or changed plan'
checks=json.loads((ROOT/'round3_precision_tools_checksums.json').read_text())
for name,digest in checks.items():
    # Notebook outputs/metadata change when VS Code saves execution.
    # Keep its distribution fingerprint, but verify only runtime code here.
    if pathlib.Path(name).suffix=='.ipynb':
        continue
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest, name
print('Python:',sys.executable)
print('Tool fingerprints verified. Original models must be in round3_results/.')
'''.replace('PLAN_SHA',PLAN_SHA)),
  code('''# One child process; loads each saved model once. Do not run training concurrently.
# If a previous audit folder exists, choose a NEW name; never overwrite evidence.
from gpu_launcher import run_logged
AUDIT_OUT='round3_precision_audit'
run_logged('audit_round3_precision.py', '--bundle', str(ROOT),
           '--runs-root', str(ROOT/'round3_results'), '--out', AUDIT_OUT)
'''),
  code('''archive=ROOT/(AUDIT_OUT+'.zip')
assert archive.is_file(), 'Check persistent launcher_logs/console.log if the audit failed'
report=json.loads((ROOT/AUDIT_OUT/'comparison.json').read_text())
print('Status:',report['status'])
print('Return:',archive.resolve())
print('This archive contains development logits/comparisons only; no weights or prompt text.')
''') ]}


def prepare(out):
 out=pathlib.Path(out);archive=out.with_suffix('.zip')
 if out.exists() or archive.exists():raise ValueError('Choose a fresh tools destination; do not overwrite an earlier package')
 out.mkdir(parents=True)
 shutil.copy2(ROOT/'scripts/audit_round3_precision.py',out/'audit_round3_precision.py')
 doc=notebook()
 for i,cell in enumerate(doc['cells']):cell['id']='precision-'+str(i)
 (out/'17_round3_precision_audit.ipynb').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
 (out/'ROUND3_PRECISION_START.txt').write_text('''ROUND 3 — INFERENCE-ONLY PRECISION AUDIT
1. Keep the original completed Windows round-three folder and working CUDA kernel.
2. Extract these FOUR ADDITIVE files into that folder. They use unique names:
   audit_round3_precision.py, 17_round3_precision_audit.ipynb,
   ROUND3_PRECISION_START.txt, round3_precision_tools_checksums.json.
   Do not replace plan.json, checksums.json, train_transformer.py or any dataset.
3. Verify all four complete final model folders remain in round3_results/:
   data_base_s42, data_en_plus_s42, data_kk_plus_s42, data_both_s42.
   Returned compact results-only folders do not contain the weights needed here.
   Existing dev_scores.json will be verified/reused if present. Missing exports
   are computed under FP32 with the already loaded model, then BF16 is compared.
4. Open 17_round3_precision_audit.ipynb and choose the EXISTING CUDA kernel.
   Stop any other training/inference processes. Run the cells in order.
   No installation, training, test inference or original-file editing occurs.
5. The child process exports development-only scores under explicit BF16 autocast,
   keeping weights FP32; capability queries distinguish native support/emulation.
   Metrics and aggregate errors are compared with Trainer logs and FP32 exports.
   Equal aggregate errors do not prove per-item identity against unavailable logs.
6. Return round3_precision_audit.zip. It includes compact FP32/BF16 logits,
   source/model fingerprints and comparison.json, never weights or prompt text.
   If the audit reports a reproduction mismatch, retain it and report the status;
   do not retrain or choose settings to make the numbers agree.
7. Re-running requires a fresh AUDIT_OUT name. Original dev_scores.json and
   previous audit folders are never overwritten. Persistent child logs are in
   launcher_logs/console.log. --out avoids the launcher's --output file/dir trap.

CLI alternative, from the ORIGINAL bundle folder:
  python audit_round3_precision.py --bundle . --runs-root round3_results --out round3_precision_audit
The exact original plan fingerprint is:
'''+PLAN_SHA+'\n',encoding='utf-8')
 checks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
 (out/'round3_precision_tools_checksums.json').write_text(json.dumps(checks,indent=2))
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
  for path in sorted(out.iterdir()):z.write(path,path.name)
 print('Prepared additive tools:',archive)
 return archive


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--out',type=pathlib.Path,default=ROOT/'data/round3_precision_tools')
 args=parser.parse_args();prepare(args.out)


if __name__=='__main__':main()
