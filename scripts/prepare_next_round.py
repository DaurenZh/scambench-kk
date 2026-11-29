"""Version the cleaned bundle, audit expansion candidates, and package Windows experiment A.

Keep development/test rows unchanged; remove entire training families whose full
text (exact or whitespace-normalized) overlaps either held partition. Historical
artifacts are never modified. Expansion candidates are not automatically added.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import shutil
import zipfile

from prepare_gpu_bundle import check_sets, records
from train_transformer import read, write

NAMES=['train_en','train_silver','dev_en','dev_silver','test_en','test_kk']


def fingerprint(text):
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()


def clean_sets(sets):
    held={fingerprint(r['text']) for n in NAMES[2:] for r in sets[n]}
    removed={r['family'] for n in NAMES[:2] for r in sets[n] if fingerprint(r['text']) in held}
    cleaned={n:[r for r in sets[n] if n not in NAMES[:2] or r['family'] not in removed] for n in NAMES}
    check_sets(cleaned)
    train={fingerprint(r['text']) for n in NAMES[:2] for r in cleaned[n]}
    assert not train & held
    return cleaned,removed


def counts(rows,classes,actions):
    return dict(rows=len(rows),families=len({r['family'] for r in rows}),
                labels={c:sum(r['label']==i for r in rows) for i,c in enumerate(classes)},
                decisions={a:sum(r['decision']==a for r in rows) for a in actions})


def expansion_audit(root,sets,removed,out):
    import pandas as pd
    frames=[pd.read_parquet(root/'data/merged'/f'{s}.parquet') for s in ['train','validation','test']]
    frame=pd.concat(frames,ignore_index=True)
    english=records(frame[frame.language.eq('en')])
    existing={r['id'] for n in NAMES for r in sets[n]}
    families={r['family'] for n in NAMES for r in sets[n]}|removed
    texts={fingerprint(r['text']) for n in NAMES for r in sets[n]}
    candidates=[]; reasons=collections.Counter(); seen=set()
    for r in english:
        if r['id'] in existing: reasons['existing_id']+=1;continue
        if r['family'] in families: reasons['existing_or_removed_family']+=1;continue
        h=fingerprint(r['text'])
        if h in texts: reasons['text_matches_existing_partition']+=1;continue
        if h in seen: reasons['duplicate_candidate_text']+=1;continue
        seen.add(h);candidates.append(r)
    # Equal text within the unused pool is deduplicated. A later audit must check
    # generated translations against held texts too; these are not yet silver.
    path=out/'expansion_candidates_en.jsonl'
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in candidates))
    report=dict(source_english_rows=len(english),candidate_rows=len(candidates),
                candidate_families=len({r['family'] for r in candidates}),excluded=dict(reasons),
                labels=dict(collections.Counter(r['label'] for r in candidates)),
                status='Eligible English candidates only; not added to experiment A; translation/review pending.',
                limitations=['Previously present in local source data, not a fresh evaluation set.',
                             'Near-duplicates and label correctness are not established by these checks.',
                             'Some candidates come from original source validation/test splits; these are not the preserved paired holdout.'])
    write(out/'expansion_audit.json',report)
    return report


def notebook(out):
    import nbformat as nb
    cells=[]
    cells.append(nb.v4.new_markdown_cell('''# Round 2 — experiment A: clean data, up to 8 epochs
Use your existing **CUDA Python environment**. Do not install another PyTorch wheel.
Extract the ZIP into a **new folder**, open this notebook in VS Code and select the working GPU kernel.
Training uses batch 1 × accumulation 32, 256 tokens, Adafactor and seed 42.
Evaluate once per epoch; stop after 2 non-improving epochs and restore the best checkpoint.
This is a new run, not a continuation of the old model. The 8-epoch budget also changes the learning-rate schedule.
'''))
    cells.append(nb.v4.new_code_cell('''import sys, pathlib, json, hashlib
import torch
from gpu_launcher import run_logged, latest_checkpoint
ROOT = pathlib.Path.cwd()
assert (ROOT / 'manifest.json').exists(), 'Open the notebook from the extracted bundle folder'
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'Select the already working CUDA kernel'
print('GPU:', torch.cuda.get_device_name(0))
print('Memory GB:', torch.cuda.get_device_properties(0).total_memory / 1024**3)
manifest = json.loads((ROOT / 'manifest.json').read_text())
for name, digest in manifest['sha256'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest, name
print({k: v['rows'] for k,v in manifest['counts'].items()})
'''))
    cells.append(nb.v4.new_code_cell('''COMMON = ['--data', '.', '--variant', 'mixed', '--target', 'risk',
          '--seed', '42', '--epochs', '8', '--max-length', '256',
          '--batch-size', '1', '--accumulation', '32', '--optimizer', 'adafactor',
          '--save-steps', '50', '--eval-strategy', 'epoch', '--early-stopping-patience', '2']
OUTPUT = 'round2_results/risk_mixed_clean_budget8_seed42'
# Fresh smoke output. A completed smoke is not the full experiment.
run_logged('train_transformer.py', 'train', *COMMON,
           '--output', 'round2_results/smoke_clean', '--smoke')
'''))
    cells.append(nb.v4.new_code_cell('''# Start a NEW run. If interrupted, use the resume cell below instead.
run_logged('train_transformer.py', 'train', *COMMON, '--output', OUTPUT)
'''))
    cells.append(nb.v4.new_markdown_cell('''## Resume only if interrupted
Leave `RESUME_INTERRUPTED = False` after a successful run. To recover a stopped full run,
set it to True and run this cell instead of starting training again. Do not resume from smoke.
Do not change the data or training arguments while resuming.
'''))
    cells.append(nb.v4.new_code_cell('''RESUME_INTERRUPTED = False
if RESUME_INTERRUPTED:
    checkpoint = latest_checkpoint(OUTPUT)
    print('Resuming:', checkpoint)
    run_logged('train_transformer.py', 'train', *COMMON, '--output', OUTPUT,
               '--resume', str(checkpoint))
'''))
    cells.append(nb.v4.new_markdown_cell('''## Evaluate the completed selected model
Run after full training returns successfully. Test scores must not determine further epochs or checkpoint choice.
The old historical paired test is for comparison; it is not a fresh confirmatory benchmark.
'''))
    cells.append(nb.v4.new_code_cell('''folder = pathlib.Path(OUTPUT)
summary = json.loads((folder/'training_summary.json').read_text())
assert summary['completed'] and (folder/'config.json').exists()
print('Training summary:', summary)
run_logged('train_transformer.py', 'evaluate', '--data', '.', '--output', OUTPUT, '--batch-size', '1')
'''))
    cells.append(nb.v4.new_code_cell('''# Compact results to send back; model/checkpoint files remain on Windows.
import zipfile
archive = pathlib.Path('round2_A_results.zip')
with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:
    for name in ['run.json', 'training_summary.json', 'validation_metrics.json', 'training_log.json',
                 'test_metrics.json', 'test_en_predictions.json', 'test_kk_predictions.json', 'console.log']:
        path = folder/name
        assert path.exists(), f'Missing result: {path}'
        z.write(path, 'risk_mixed_clean_budget8_seed42/'+name)
    z.write('manifest.json', 'manifest.json')
    z.write('cleaning_audit.json', 'cleaning_audit.json')
print('Return:', archive.resolve(), 'bytes:', archive.stat().st_size)
'''))
    doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (select existing CUDA environment)','language':'python','name':'python3'}})
    nb.validate(doc);nb.write(doc,out/'09_round2_training.ipynb')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=pathlib.Path,default=pathlib.Path('data/gpu_bundle'))
    p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('data/gpu_round2_clean'))
    args=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1]
    if args.out.exists():raise SystemExit('Choose a new output folder; versioned bundles are immutable')
    original={n:read(args.source,n) for n in NAMES};sets,removed=clean_sets(original)
    args.out.mkdir(parents=True)
    old=json.loads((args.source/'manifest.json').read_text())
    manifest=dict(old,version='round2-clean-v1',counts={},sha256={},
                  parent_manifest_sha256=hashlib.sha256((args.source/'manifest.json').read_bytes()).hexdigest(),
                  cleaning='Preserve dev/test bytes; exclude training families sharing whitespace-normalized full text with dev/test.')
    audit=dict(removed_training_families=sorted(removed),removed_rows={},before={},after={},
               preserved_partitions=NAMES[2:],overlap_after_cleaning=0,
               limitations='Full-text exact/whitespace match only; near-duplicates are not ruled out.')
    for n,rows in sets.items():
        path=args.out/f'{n}.jsonl'
        if n in NAMES[2:]:shutil.copy2(args.source/path.name,path)
        else:path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
        manifest['sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        manifest['counts'][n]=counts(rows,old['classes'],old['decision_classes'])
        audit['before'][n]=len(original[n]);audit['after'][n]=len(rows)
        audit['removed_rows'][n]=len(original[n])-len(rows)
        if n in NAMES[2:]:assert manifest['sha256'][path.name]==old['sha256'][path.name]
    write(args.out/'manifest.json',manifest);write(args.out/'cleaning_audit.json',audit)
    expansion=expansion_audit(root,original,removed,args.out)
    for name in ['train_transformer.py','gpu_launcher.py']:
        shutil.copy2(root/'scripts'/name,args.out/name)
    notebook(args.out)
    (args.out/'START_HERE.txt').write_text('''ROUND 2 — WINDOWS / VS CODE\n1. Extract this ZIP into a NEW folder. Keep your previous results.\n2. Open 09_round2_training.ipynb; select the existing working CUDA Python kernel.\n3. Run checks and smoke, then full training. Do not install another CUDA wheel.\n4. Maximum 8 epochs, early stopping after 2 non-improving epoch evaluations.\n5. If interrupted, use the resume cell; do not restart the full-training cell.\n6. Evaluate only the completed selected model, then create round2_A_results.zip.\n7. Return round2_A_results.zip. Do not change data/settings based on test scores.\n\nExpansion candidates are NOT included in training. They need review and translation.\nThe baseline/data protocol differs from the previous run; compare new matched baselines.\n''')
    write(args.out/'bundle_checksums.json',{
        path.name:hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.out.iterdir()) if path.is_file() and path.name!='bundle_checksums.json'})
    with zipfile.ZipFile(args.out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.out.iterdir()):
            if path.is_file():z.write(path,path.name)
    print(json.dumps(dict(cleaning=audit,expansion=expansion,zip=str(args.out.with_suffix('.zip'))),indent=2))


if __name__=='__main__':main()
