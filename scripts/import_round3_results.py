"""Verify fixed-update Round 3 development-only returns against the frozen bundle.

No model loading, test evaluation or test predictions are required. Binary F1
is reconstructed from returned error counts and manifest supports. Three-class
F1 remains a logged metric until development logits/predictions are supplied.
"""
import argparse
import csv
import hashlib
import json
import math
import pathlib
import zipfile
from run_round3 import verify_bundle

ROOT=pathlib.Path(__file__).resolve().parents[1]
REQUIRED=['run.json','training_summary.json','training_log.json','validation_metrics.json','training_resources.json','console.log']
BANNED=['test_metrics.json','test_en_predictions.json','test_kk_predictions.json']


def sha(data):return hashlib.sha256(data).hexdigest()
def load(data):return json.loads(data.decode('utf-8-sig'))
def close(a,b):return isinstance(a,(int,float)) and isinstance(b,(int,float)) and math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-8


def returned_files(source):
    source=pathlib.Path(source)
    if source.is_dir():
        if not (source/'plan.json').is_file():raise ValueError('Point to the returned folder containing plan.json and run subfolders')
        return {str(p.relative_to(source)).replace('\\','/'):p.read_bytes() for p in source.rglob('*') if p.is_file() and p.suffix in ['.json','.log']}
    with zipfile.ZipFile(source) as z:
        entries=z.infolist();names=[info.filename for info in entries if not info.is_dir()]
        if len(set(names))!=len(names):raise ValueError('Duplicate result archive entry')
        prefixes=[name[:-len('plan.json')] for name in names if pathlib.PurePosixPath(name).name=='plan.json']
        if len(prefixes)!=1:raise ValueError('Expected one returned plan.json')
        prefix=prefixes[0];files={}
        for info in entries:
            name=info.filename
            if info.is_dir() or not name.startswith(prefix):continue
            relative=name[len(prefix):]
            if pathlib.PurePosixPath(relative).is_absolute() or '..' in pathlib.PurePosixPath(relative).parts or '\\' in relative:raise ValueError('Unsafe result archive path')
            if info.file_size>50_000_000:raise ValueError('Unexpectedly large result record')
            if pathlib.PurePosixPath(relative).suffix in ['.json','.log']:files[relative]=z.read(info)
        return files


def metric_values(row):return {k:v for k,v in row.items() if k.startswith('eval_') and k not in ['eval_runtime','eval_samples_per_second','eval_steps_per_second']}


def binary_from_counts(misses,false_alarms,legitimate,attacks):
    if type(misses) is not int or type(false_alarms) is not int or not 0<=misses<=attacks or not 0<=false_alarms<=legitimate:raise ValueError('Invalid binary error counts')
    tp=attacks-misses;tn=legitimate-false_alarms
    attack_f1=2*tp/(2*tp+false_alarms+misses) if 2*tp+false_alarms+misses else 0.
    legitimate_f1=2*tn/(2*tn+false_alarms+misses) if 2*tn+false_alarms+misses else 0.
    return (attack_f1+legitimate_f1)/2


def verify_run(payload,spec,manifest,manifest_hash,runner_hash):
    run=payload['run.json'];summary=payload['training_summary.json'];validation=payload['validation_metrics.json'];logs=payload['training_log.json'];resource=payload['training_resources.json']
    if run.get('smoke') is not False or run.get('command')!='train':raise ValueError('Expected a full training run')
    for key,value in spec.items():
        if key in ['id','dataset','group']:continue
        if run.get(key)!=value:raise ValueError('Run differs from frozen plan: '+key)
    if run.get('manifest_sha256')!=manifest_hash or run.get('runner_script_sha256')!=runner_hash:raise ValueError('Data/runner fingerprint differs from frozen bundle')
    if run.get('requested_model_revision')!=spec['model_revision']:raise ValueError('Pretrained initialization is not pinned')
    expected_protocol=dict(max_steps=spec['max_updates'],eval_strategy='steps',eval_steps=spec['eval_every_updates'],save_steps=spec['eval_every_updates'],warmup_steps=spec['warmup_updates'],warmup_ratio=0.,learning_rate=spec['learning_rate'],lr_scheduler_type='linear')
    if run.get('training_protocol')!=expected_protocol:raise ValueError('Effective schedule differs from fixed-update protocol')
    counts=manifest['counts'];train_count=sum(counts[n]['rows'] for n in ['train_en','train_silver']);dev_count=sum(counts[n]['rows'] for n in ['dev_en','dev_silver'])
    if (run.get('train_rows'),run.get('dev_rows'))!=(train_count,dev_count):raise ValueError('Train/dev row counts differ')
    if spec['context_policy']=='head_tail' and (run.get('train_windows'),run.get('dev_windows'))!=(train_count,dev_count):raise ValueError('Unexpected window count for head-tail')
    if (summary.get('completed') is not True or summary.get('global_step')!=spec['max_updates'] or summary.get('actual_optimizer_updates')!=spec['max_updates'] or summary.get('configured_max_updates')!=spec['max_updates'] or summary.get('stopped_before_budget') is not False):raise ValueError('Full fixed-update budget was not completed')
    evaluations={};restored=[];training_finished=False
    for row in logs:
        if 'train_runtime' in row:training_finished=True
        for key,value in row.items():
            if isinstance(value,float) and not math.isfinite(value):raise ValueError('Nonfinite training log value')
        if 'eval_macro_f1' not in row:continue
        step=row.get('step')
        if step in evaluations:
            if not training_finished or step!=spec['max_updates']:raise ValueError('Unexpected duplicate scheduled evaluation')
            restored.append(row)
        else:evaluations[step]=row
    expected_steps=list(range(spec['eval_every_updates'],spec['max_updates']+1,spec['eval_every_updates']))
    if not expected_steps or expected_steps[-1]!=spec['max_updates']:expected_steps.append(spec['max_updates'])
    if sorted(evaluations)!=expected_steps:raise ValueError('Evaluation opportunities differ from frozen schedule')
    best=max(evaluations.values(),key=lambda r:r['eval_macro_f1'])
    checkpoint=summary.get('best_model_checkpoint','').replace('\\','/').rstrip('/').split('/')[-1]
    if checkpoint!='checkpoint-'+str(best['step']) or not close(summary.get('best_metric'),best['eval_macro_f1']):raise ValueError('Selected checkpoint is inconsistent with development history')
    if not restored or restored[-1]['step']!=spec['max_updates'] or metric_values(validation)!=metric_values(best):raise ValueError('Final selected-checkpoint validation does not match best development values')
    if metric_values(restored[-1])!=metric_values(validation):raise ValueError('Saved validation differs from restored-model evaluation')
    if not close(summary.get('actual_epoch'),validation.get('epoch')):raise ValueError('Final epoch metadata disagrees')
    # Check errors and binary F1 against frozen class supports, without opening tests.
    supports={language:counts[name]['labels'] for language,name in [('en','dev_en'),('kk','dev_silver')]}
    supports['pooled']={label:sum(s[label] for s in supports.values()) for label in manifest['classes']}
    for language,labels in supports.items():
        prefix='eval_' if language=='pooled' else 'eval_'+language+'_'
        misses=validation.get(prefix+'attack_misses');false_alarms=validation.get(prefix+'legitimate_false_alarms')
        binary=binary_from_counts(misses,false_alarms,labels['LEGITIMATE'],labels['SUSPICIOUS']+labels['SCAM'])
        if not close(binary,validation.get(prefix+'binary_macro_f1')):raise ValueError('Binary F1 disagrees with returned errors/supports')
        for metric in ['macro_f1','accuracy','scam_recall']:
            value=validation.get(prefix+metric)
            if not isinstance(value,(float,int)) or not math.isfinite(value) or not 0<=value<=1:raise ValueError('Invalid development metric')
        if abs(validation[prefix+'accuracy']*sum(labels.values())-round(validation[prefix+'accuracy']*sum(labels.values())))>1e-6:raise ValueError('Accuracy is inconsistent with development support')
        if abs(validation[prefix+'scam_recall']*labels['SCAM']-round(validation[prefix+'scam_recall']*labels['SCAM']))>1e-6:raise ValueError('SCAM recall is inconsistent with support')
    for error in ['attack_misses','legitimate_false_alarms']:
        if validation['eval_'+error]!=validation['eval_en_'+error]+validation['eval_kk_'+error]:raise ValueError('Language error counts do not sum to pooled count')
    allocated=resource.get('peak_allocated_bytes');reserved=resource.get('peak_reserved_bytes')
    if type(allocated) is not int or type(reserved) is not int or not 0<allocated<=reserved:raise ValueError('Invalid reported CUDA memory peaks')
    runtime=[r['train_runtime'] for r in logs if 'train_runtime' in r]
    if len(runtime)!=1 or not close(runtime[0],resource.get('trainer_runtime_seconds')):raise ValueError('Training runtime differs across records')
    if resource.get('training_precision') not in ['bf16','fp16']:raise ValueError('Unknown reported mixed-precision setting')
    if not isinstance(resource.get('synchronized_wall_seconds'),(float,int)) or not math.isfinite(resource['synchronized_wall_seconds']) or resource['synchronized_wall_seconds']<=0:raise ValueError('Invalid reported wall time')
    curve=[dict(step=r['step'],epoch=r['epoch'],pooled_f1=r['eval_macro_f1'],en_f1=r['eval_en_macro_f1'],silver_kk_f1=r['eval_kk_macro_f1'],loss=r['eval_loss']) for _,r in sorted(evaluations.items())]
    return dict(id=spec['id'],dataset=spec['dataset'],seed=spec['seed'],updates=summary['global_step'],selected_checkpoint=checkpoint,selected_update=best['step'],
                train_rows=train_count,dev_rows=dev_count,actual_epoch=summary['actual_epoch'],validation=validation,curve=curve,
                resources=dict(reported_gpu=resource['gpu'],reported_mixed_precision=resource['training_precision'],wall_minutes=resource['synchronized_wall_seconds']/60,
                    allocated_MiB=allocated/1024**2,reserved_MiB=reserved/1024**2,resumed_segment=resource['resumed_segment'],scope=resource['scope']))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=pathlib.Path);p.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle');p.add_argument('--out',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/gpu_verified_initial');args=p.parse_args()
    if args.out.exists():raise ValueError('Choose a fresh versioned verification directory')
    bundle=args.bundle.resolve();plan=verify_bundle(bundle);files=returned_files(args.source)
    for name in ['plan.json','data_audit.json']:
        if files.get(name)!=(bundle/name).read_bytes():raise ValueError('Returned '+name+' differs from frozen bundle')
    if any(pathlib.PurePosixPath(name).name in BANNED for name in files):raise ValueError('Expected development-only return; reference test artifacts are present')
    source_runs={pathlib.PurePosixPath(name).parts[0] for name in files if name.endswith('/run.json')}
    planned={r['id']:r for r in plan['runs']}
    if source_runs-set(planned):raise ValueError('Unknown returned run')
    ledger=load(files['summary.json']);completed={r['id']:r for r in ledger['runs'] if r['status']=='completed'}
    if set(completed)!=source_runs:raise ValueError('Execution ledger does not match actual returned runs')
    reports=[];archive={name:files[name] for name in ['plan.json','data_audit.json','summary.json']};score_exports={}
    if 'dtype_diagnostic.json' in files:
        load(files['dtype_diagnostic.json'])
        archive['dtype_diagnostic.json']=files['dtype_diagnostic.json']
    runner_hash=sha((bundle/'train_transformer.py').read_bytes())
    for run_id in sorted(source_runs):
        content={name:files[run_id+'/'+name] for name in REQUIRED};payload={name:load(data) for name,data in content.items() if name.endswith('.json')}
        spec=planned[run_id];path=bundle/'datasets'/spec['dataset']/'manifest.json';report=verify_run(payload,spec,load(path.read_bytes()),sha(path.read_bytes()),runner_hash)
        if not close(completed[run_id]['best_dev_macro_f1'],report['validation']['eval_macro_f1']):raise ValueError('Ledger metric disagrees with run')
        reports.append(report);archive.update({run_id+'/'+name:data for name,data in content.items()})
        score_name=run_id+'/dev_scores.json'
        if score_name in files:
            scores=load(files[score_name])
            if scores.get('partition_selection')!='dev_only' or set(scores.get('partitions',{}))!={'dev_en','dev_silver'}:
                raise ValueError('Expected development-only score partitions')
            archive[score_name]=files[score_name]
            score_exports[run_id]=dict(artifact='returned/'+score_name,status='Archived for independent score analysis; metric reproduction is not assumed')
    if not reports:raise ValueError('No completed full runs returned')
    report=dict(schema='round3-development-verification-v1',status='Fixed-budget metadata, selection and binary count arithmetic verified',runs=reports,development_score_exports=score_exports,
                tests='No test evaluation artifacts returned; importer performs no test inference.',
                limitations=['Development scores, not test scores; silver Kazakh remains incompletely reviewed.',
                    'Logged three-class F1 is checked against logs. Exported-score metrics require separate analysis; different inference precision may change predictions.' if score_exports else 'Three-class F1 not independently recomputed: development logits/predictions were not returned.',
                    'One seed per configuration; aggregate logs do not establish seed stability.',
                    'All returned runs select the last scheduled update; longer-budget behavior remains unmeasured.' if all(r['selected_update']==r['updates'] for r in reports) else 'Development-selected checkpoints are conditional on this fixed budget.',
                    'Mixed-precision flags are reported records. See any returned capability diagnostic for native hardware support.',
                    'Logs/resources are returned records, not an independent replay of model weights.'],
                source_file_sha256={name:sha(data) for name,data in archive.items()})
    args.out.mkdir(parents=True)
    for name,data in archive.items():
        path=args.out/'returned'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    (args.out/'verification.json').write_text(json.dumps(report,indent=2))
    with (args.out/'comparison.csv').open('w',newline='') as stream:
        fields=['id','train_rows','updates','selected_checkpoint','pooled_dev_f1','en_dev_f1','silver_kk_dev_f1','pooled_binary_f1','attack_misses','false_alarms','wall_minutes','allocated_MiB','reserved_MiB']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for r in reports:
            v=r['validation'];writer.writerow(dict(id=r['id'],train_rows=r['train_rows'],updates=r['updates'],selected_checkpoint=r['selected_checkpoint'],pooled_dev_f1=v['eval_macro_f1'],en_dev_f1=v['eval_en_macro_f1'],silver_kk_dev_f1=v['eval_kk_macro_f1'],pooled_binary_f1=v['eval_binary_macro_f1'],attack_misses=v['eval_attack_misses'],false_alarms=v['eval_legitimate_false_alarms'],**{k:r['resources'][k] for k in ['wall_minutes','allocated_MiB','reserved_MiB']}))
    print('Verified development-only runs:',[(r['id'],r['validation']['eval_macro_f1']) for r in reports]);print('Saved:',args.out)


if __name__=='__main__':main()
