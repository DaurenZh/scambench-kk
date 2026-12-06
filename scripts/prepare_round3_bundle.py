"""Package controlled data/context experiments for the existing 4 GB CUDA kernel.

Source train/dev/test contents remain unchanged. Messages are recovered from
original records or the exact translation cache, never guessed from newlines.
Human label/translation review remains pending. No model training happens here.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import shutil
import zipfile
from train_transformer import CLASSES,read,write
from prepare_next_round import NAMES,counts,fingerprint
from prepare_gpu_bundle import check_sets

ROOT=pathlib.Path(__file__).resolve().parents[1]
REVISION='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def variants(clean,expanded):
    additions={}
    for name in NAMES[:2]:
        known={r['id']:r for r in clean[name]}
        current={r['id']:r for r in expanded[name]}
        if not set(known)<=set(current) or any(known[k]!=current[k] for k in known):
            raise ValueError('Expanded training changed an existing row')
        additions[name]=[r for r in expanded[name] if r['id'] not in known]
    for name in NAMES[2:]:
        if clean[name]!=expanded[name]:raise ValueError('Held-out records changed')
    if len(additions['train_en'])!=len(additions['train_silver']):raise ValueError('Expansion must be paired')
    if {r['family'] for r in additions['train_en']}!={r['family'] for r in additions['train_silver']}:raise ValueError('Expansion family pairing differs')
    result={}
    for key,add_en,add_kk in [('base',False,False),('en_plus',True,False),('kk_plus',False,True),('both',True,True)]:
        result[key]={n:list(clean[n]) for n in NAMES}
        if add_en:result[key]['train_en']+=additions['train_en']
        if add_kk:result[key]['train_silver']+=additions['train_silver']
        check_sets(result[key])
        held={fingerprint(r['text']) for n in NAMES[2:] for r in result[key][n]}
        if {fingerprint(r['text']) for n in NAMES[:2] for r in result[key][n]}&held:raise ValueError('Text crosses training/held partitions')
    return result


def message_index():
    import pandas as pd
    frames=[pd.read_parquet(ROOT/'data/merged'/(name+'.parquet'),columns=['id','messages']) for name in ['train','validation','test']]
    originals={r['id']:json.loads(r['messages']) for f in frames for r in f.to_dict('records')}
    old=pd.read_parquet(ROOT/'data/silver/silver_kk.parquet',columns=['id','messages'])
    silver={r['id']:json.loads(r['messages']) for r in old.to_dict('records')}
    cache_path=ROOT/'data/experiments/round2_2026-11-24/expansion_translation/message_cache.jsonl'
    cache={r['source']:r for r in map(json.loads,cache_path.read_text().splitlines())}
    return originals,silver,cache


def with_messages(row,index):
    originals,silver,cache=index;identifier=row['id']
    if identifier in originals:messages=originals[identifier]
    elif identifier in silver:messages=silver[identifier]
    elif identifier.endswith('::kk_mt_round2'):
        source=identifier[:-len('::kk_mt_round2')]
        messages=[]
        for message in originals[source]:
            item=cache[message.get('content') or '']
            if item['status']!='pass':raise ValueError('Translation did not pass its original automatic checks')
            messages.append(dict(message,content=item['translation']))
    else:raise ValueError('Original message boundaries unavailable: '+identifier)
    clean=[]
    for message in messages:
        if message.get('role') not in ['system','user','assistant','tool']:raise ValueError('Unsupported original role')
        clean.append(dict(role=message['role'],content=message.get('content') or ''))
    if '\n'.join(m['content'] for m in clean)!=row['text']:raise ValueError('Recovered messages changed original text')
    return dict(row,messages=clean)


def experiment_plan(max_updates=1000):
    common=dict(model='FacebookAI/xlm-roberta-base',model_revision=REVISION,target='risk',variant='mixed',
                batch_size=1,accumulation=32,optimizer='adafactor',max_updates=max_updates,
                eval_every_updates=250,warmup_updates=min(100,max_updates//10),learning_rate=2e-5,
                early_stopping_patience=0,save_steps=50,max_length=256,input_format='contents',context_policy='head_tail',window_overlap=64)
    runs=[]
    for dataset in ['base','en_plus','kk_plus','both']:
        runs.append(dict(id='data_'+dataset+'_s42',group='data_ablation',dataset=dataset,seed=42,**common))
    for mode,overrides in [('roles',dict(input_format='role_tags')),('long512',dict(max_length=512)),('windows',dict(context_policy='sliding_window'))]:
        run=dict(common);run.update(overrides)
        runs.append(dict(id='context_'+mode+'_s42',group='context',dataset='both',seed=42,**run))
    for dataset in ['base','both']:
        for seed in [0,1]:runs.append(dict(id='replicate_'+dataset+'_s'+str(seed),group='replication',dataset=dataset,seed=seed,**common))
    return dict(schema='round3-fixed-update-v1',runs=runs,model_revision=REVISION,
                protocol=dict(selection='Development macro-F1 only; no reference-test results used for choices.',
                    purpose='Exploratory fixed-update screen, not a replication of the old eight-epoch A/B budget.',
                    controls='All listed runs share optimizer-update, warmup and evaluation budgets. Sliding windows change text exposure and compute per conversation; report window counts.',
                    holdout='Fresh evaluation requires independent humans; currently pending. Historical test evaluation is explicit and separate.',
                    review='Existing automatic-only training pool is unchanged. No reviewed-data improvement is claimed.',
                    default_execution='Smoke then one selected run. Full matrix requires explicit group selection.',
                    memory='512-token and sliding-window configurations need separate smoke tests on 4 GB; no fit guarantee.',
                    schedule='Four primary data runs; optional context and two additional seeds for both fixed endpoint datasets. Retain all runs.'))


def notebook(out):
    import nbformat as nb
    cells=[nb.v4.new_markdown_cell('''# Round 3 — controlled experiments on your existing 4 GB GPU
Keep the working CUDA kernel. Extract to a new folder. No package installation cell is included.
Training/development text is the historical source data with human review pending.
Independent reviewed fresh evaluation is not yet available. Training never evaluates a test partition.
Start with the base smoke check, then base and both with the same fixed budget.
'''),nb.v4.new_code_cell('''import pathlib,sys,json,torch
from run_round3 import main as run_round3
ROOT=pathlib.Path.cwd()
assert (ROOT/'plan.json').exists(), 'Open this notebook from the extracted bundle root'
print('Python:',sys.executable,'PyTorch:',torch.__version__)
assert torch.cuda.is_available(), 'Select the existing working CUDA kernel'
print(torch.cuda.get_device_name(0),torch.cuda.get_device_properties(0).total_memory/1024**3,'GiB')
run_round3(['list'])
'''),nb.v4.new_code_cell('''# Two-update smoke only. Does not count as a completed experiment.
RUN='data_base_s42'
run_round3(['smoke','--run',RUN])
'''),nb.v4.new_code_cell('''# First controlled full run. Uses 1,000 optimizer updates, no test evaluation.
run_round3(['train','--run',RUN])
'''),nb.v4.new_code_cell('''# Then train the matched expanded endpoint. Run its smoke first.
RUN='data_both_s42'
run_round3(['smoke','--run',RUN])
run_round3(['train','--run',RUN])
'''),nb.v4.new_markdown_cell('''If interrupted, change RUN to the affected full experiment and use resume below.
Do not use a smoke checkpoint or restart completed runs. The 4 GB context experiments
need independent smoke checks; a 512-token OOM is a memory result, not a failed baseline.
'''),nb.v4.new_code_cell('''RESUME_INTERRUPTED=False
if RESUME_INTERRUPTED:
    run_round3(['resume','--run',RUN])
'''),nb.v4.new_code_cell('''# Compact logs + validation metrics only. No weights or prompts.
run_round3(['summarize'])
run_round3(['export'])
''')]
    doc=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3 (existing CUDA kernel)','language':'python','name':'python3'}})
    nb.validate(doc);nb.write(doc,out/'15_round3_controlled.ipynb')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle');p.add_argument('--max-updates',type=int,default=1000)
    args=p.parse_args()
    if args.max_updates<250:raise ValueError('Screening budget must include at least one 250-update development evaluation')
    if args.out.exists():raise ValueError('Choose a fresh immutable bundle destination')
    clean={n:read(ROOT/'data/gpu_round2_clean',n) for n in NAMES};expanded={n:read(ROOT/'data/gpu_round2_expanded',n) for n in NAMES}
    sets=variants(clean,expanded);index=message_index()
    enriched={r['id']:with_messages(r,index) for n in NAMES for r in expanded[n]}
    manifest=json.loads((ROOT/'data/gpu_round2_expanded/manifest.json').read_text())
    args.out.mkdir(parents=True)
    allcounts={}
    for variant,partitions in sets.items():
        dest=args.out/'datasets'/variant;dest.mkdir(parents=True)
        info=dict(version='round3-roles-preserved-v1',classes=CLASSES,decision_classes=manifest['decision_classes'],counts={},sha256={},
                  source_manifest_sha256=sha(ROOT/'data/gpu_round2_expanded/manifest.json'),
                  contents='Original text, family and labels unchanged; recovered role/content messages added.',human_review='pending',historical_test='Repeatedly consulted exploratory reference; not fresh evaluation.')
        for name,rows in partitions.items():
            path=dest/(name+'.jsonl');path.write_text(''.join(json.dumps(enriched[r['id']],ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
            info['sha256'][path.name]=sha(path);info['counts'][name]=counts(rows,CLASSES,manifest['decision_classes'])
        write(dest/'manifest.json',info);allcounts[variant]=info['counts']
    write(args.out/'plan.json',experiment_plan(args.max_updates));write(args.out/'data_audit.json',dict(variants=allcounts,recovered_message_rows=len(enriched),exact_text_matches=len(enriched),review_status='pending',source_manifest_sha256=sha(ROOT/'data/gpu_round2_expanded/manifest.json')))
    for name in ['train_transformer.py','gpu_launcher.py','run_round3.py','export_xlmr_scores.py']:
        shutil.copy2(ROOT/'scripts'/name,args.out/name)
    notebook(args.out)
    (args.out/'START_HERE.txt').write_text('''ROUND 3 — EXISTING GTX 1650 Ti 4 GB CUDA ENVIRONMENT
1. Extract into a NEW folder. Keep previous model folders and packages.
2. Open 15_round3_controlled.ipynb in VS Code. Select the working CUDA kernel.
3. Run environment check and base smoke; then train data_base_s42.
4. Smoke and train data_both_s42. Both receive the same 1,000-update budget.
5. Use resume for interruption, not the fresh training cell.
6. Run summarize/export and return round3_results.zip (logs/dev metrics, no weights).
7. Remaining English-only/Kazakh-only ablations:
   python run_round3.py smoke --run data_en_plus_s42
   python run_round3.py train --run data_en_plus_s42
   python run_round3.py smoke --run data_kk_plus_s42
   python run_round3.py train --run data_kk_plus_s42
8. Optional context/replication runs: python run_round3.py list . Smoke each new context first.
   Longer-input runs may exceed 4 GB; record OOM without silently changing settings.
9. Reference tests require an explicit separate command after settings are frozen:
   python run_round3.py evaluate --run <id> --historical-test
   Fresh independently reviewed test: pending. Do not select settings using test scores.

Fixed 1,000-update runs are exploratory screens, not exact repeats of the old A/B
8-epoch runs. All screening variants share warmup/evaluation/update settings.
No native-speaker review is claimed. No new model weights are included.
''')
    files={str(p.relative_to(args.out)):sha(p) for p in args.out.rglob('*') if p.is_file()}
    write(args.out/'checksums.json',files)
    with zipfile.ZipFile(args.out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(args.out.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(args.out))
    print('Packaged',args.out.with_suffix('.zip'),'MB',round(args.out.with_suffix('.zip').stat().st_size/1e6,1))
    print('Training counts',{k:v['train_en']['rows']+v['train_silver']['rows'] for k,v in allcounts.items()})


if __name__=='__main__':main()
