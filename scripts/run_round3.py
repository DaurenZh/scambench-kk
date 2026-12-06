"""Explicit, resumable Windows/CUDA execution of the frozen round-three matrix.

Training never evaluates reference tests. Test evaluation is a separate explicit
command and remains historical/exploratory. No dependencies are installed here.
"""
import argparse
import collections
import hashlib
import json
import pathlib
import sys
import zipfile
from gpu_launcher import run_logged,latest_checkpoint

ARTIFACTS=['run.json','training_summary.json','training_resources.json','validation_metrics.json','training_log.json','console.log','test_metrics.json','test_en_predictions.json','test_kk_predictions.json']


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def training_arguments(run,output,smoke=False,resume=None):
    values=['train','--data','datasets/'+run['dataset'],'--output',str(output),'--epochs','8']
    mapping={'variant':'variant','target':'target','model':'model','model_revision':'model-revision','seed':'seed',
             'max_length':'max-length','batch_size':'batch-size','accumulation':'accumulation','optimizer':'optimizer',
             'save_steps':'save-steps','input_format':'input-format','context_policy':'context-policy','window_overlap':'window-overlap',
             'max_updates':'max-updates','eval_every_updates':'eval-every-updates','warmup_updates':'warmup-updates','learning_rate':'learning-rate'}
    config=dict(run)
    if smoke:config.update(max_updates=2,eval_every_updates=1,warmup_updates=0)
    for key,argument in mapping.items():values.extend(['--'+argument,str(config[key])])
    values.extend(['--eval-strategy','steps','--early-stopping-patience','0'])
    if smoke:values.append('--smoke')
    if resume:values.extend(['--resume',str(resume)])
    return values


def verify_bundle(root):
    checks=load(root/'checksums.json')
    for name,digest in checks.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root):raise ValueError('Bundle path escapes root')
        if sha(path)!=digest:raise ValueError('Bundle checksum mismatch: '+name)
    return load(root/'plan.json')


def summarize(root,plan):
    result=[]
    for run in plan['runs']:
        folder=root/'round3_results'/run['id'];entry=dict(id=run['id'],group=run['group'],dataset=run['dataset'],seed=run['seed'],status='not_run')
        if (folder/'training_summary.json').exists():
            summary=load(folder/'training_summary.json');info=load(folder/'run.json')
            if info.get('smoke'):raise ValueError('Smoke mislabeled as full run')
            if summary.get('completed') and summary['global_step']==run['max_updates']:
                entry.update(status='completed',updates=summary['global_step'],best_dev_macro_f1=summary['best_metric'],best_checkpoint=summary['best_model_checkpoint'])
                if (folder/'validation_metrics.json').exists():entry['validation']=load(folder/'validation_metrics.json')
            else:entry.update(status='incomplete_budget',updates=summary.get('global_step'))
        elif folder.exists():entry['status']='interrupted_or_failed'
        result.append(entry)
    groups={}
    for dataset in ['base','both']:
        entries=[r for r in result if r['dataset']==dataset and r['group'] in ['data_ablation','replication'] and r['status']=='completed']
        scores=[r['best_dev_macro_f1'] for r in entries]
        if scores:
            import statistics
            groups[dataset]=dict(seeds=[r['seed'] for r in entries],n=len(scores),mean_best_dev_macro_f1=statistics.mean(scores),sample_sd=statistics.stdev(scores) if len(scores)>1 else None,
                                 scope='Development-selected scores, not independent test confirmation. Retain all runs; report absent seeds.')
    report=dict(status='GPU execution ledger; missing runs are not results',runs=result,replication=groups,selection='Development only. No test-based winner selection.',human_review='pending',fresh_holdout='pending')
    (root/'round3_results').mkdir(exist_ok=True)
    (root/'round3_results/summary.json').write_text(json.dumps(report,indent=2))
    return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['list','smoke','train','resume','evaluate','summarize','export'])
    p.add_argument('--bundle',type=pathlib.Path,default=pathlib.Path.cwd());p.add_argument('--run');p.add_argument('--group',choices=['data_ablation','context','replication'])
    p.add_argument('--historical-test',action='store_true');args=p.parse_args(argv);root=args.bundle.resolve()
    plan=verify_bundle(root)
    if args.command=='list':
        for run in plan['runs']:print(run['id'],run['group'],run['dataset'],'seed',run['seed'],'updates',run['max_updates'],run['input_format'],run['context_policy'],run['max_length'])
        return
    if args.command in ['summarize','export']:
        report=summarize(root,plan)
        if args.command=='export':
            path=root/'round3_results.zip'
            with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
                z.write(root/'plan.json','plan.json');z.write(root/'data_audit.json','data_audit.json');z.write(root/'round3_results/summary.json','summary.json')
                for run in plan['runs']:
                    for name in ARTIFACTS:
                        source=root/'round3_results'/run['id']/name
                        if source.exists():z.write(source,run['id']+'/'+name)
            print('Return:',path)
        else:print(json.dumps(report,indent=2))
        return
    selected=[r for r in plan['runs'] if r['id']==args.run] if args.run else [r for r in plan['runs'] if r['group']==args.group] if args.group else []
    if not selected:p.error('Choose --run <id> or an explicit --group')
    if args.command=='evaluate' and not args.historical_test:p.error('Reference tests are historical; pass --historical-test only after freezing choices')
    for run in selected:
        folder=pathlib.Path('round3_results')/run['id'];absolute=root/folder
        if args.command=='smoke':
            folder=pathlib.Path('round3_smoke')/run['id']
            if (root/folder).exists():raise ValueError('Smoke destination exists; inspect it before choosing a fresh bundle')
            values=training_arguments(run,folder,smoke=True)
        elif args.command=='resume':
            summary=absolute/'training_summary.json'
            if summary.exists() and load(summary).get('completed'):raise ValueError('Completed run cannot be resumed')
            values=training_arguments(run,folder,resume=latest_checkpoint(absolute))
        elif args.command=='train':
            if absolute.exists():raise ValueError('Run folder exists; use resume for interruption')
            smoke=root/'round3_smoke'/run['id']/'training_summary.json'
            if not smoke.exists() or not load(smoke).get('completed'):raise ValueError('Run smoke successfully before full training: '+run['id'])
            values=training_arguments(run,folder)
        else:
            summary=load(absolute/'training_summary.json')
            if not summary.get('completed') or summary['global_step']!=run['max_updates']:raise ValueError('Full controlled budget not completed')
            values=['evaluate','--data','datasets/'+run['dataset'],'--output',str(folder),'--batch-size','1']
        run_logged('train_transformer.py',*values,cwd=root)


if __name__=='__main__':main()
