"""Compare verified round-2 A predictions with clean TF-IDF and historical XLM-R."""
import csv
import hashlib
import html
import json
import pathlib

from import_gpu_results import align_predictions
from summarize_deadline_results import paired_family_bootstrap
from train_transformer import read, write

ROOT=pathlib.Path('data/experiments/round2_2026-11-24')
OLD=pathlib.Path('data/experiments/deadline_2026-11-23/xlmr_mixed_risk')
NEW=ROOT/'xlmr_A_verified'


def load(path):return json.loads(path.read_text())


def main():
    status=load(NEW/'verification.json')
    assert status['status']=='verified completed run; metrics recomputed'
    incoming=pathlib.Path('data/imports/round2_A_results')
    assert (incoming/'manifest.json').read_bytes()==pathlib.Path('data/gpu_round2_clean/manifest.json').read_bytes()
    assert load(incoming/'cleaning_audit.json')==load(pathlib.Path('data/gpu_round2_clean/cleaning_audit.json'))
    summary=load(NEW/'training_summary.json');run=load(NEW/'run.json');logs=load(NEW/'training_log.json')
    evaluations=[];seen=set()
    for row in logs:
        if 'eval_macro_f1' not in row or row['step'] in seen:continue
        seen.add(row['step']);evaluations.append(row)
    best=max(evaluations,key=lambda r:r['eval_macro_f1'])
    assert abs(best['eval_macro_f1']-summary['best_metric'])<1e-10
    assert summary['best_model_checkpoint'].replace('\\','/').endswith('/checkpoint-'+str(best['step']))
    assert abs(load(NEW/'validation_metrics.json')['eval_macro_f1']-best['eval_macro_f1'])<1e-10
    report=dict(training=dict(actual_epochs=summary['actual_epoch'],maximum_epochs=run['epochs'],
                selected_epoch=best['epoch'],selected_step=best['step'],validation_macro_f1=best['eval_macro_f1']),
                metrics=[],comparisons={},changes={},
                protocol_caveats=['Round 2 uses cleaned training, epoch-based selection, a different training budget/schedule and different library versions.',
                                 'Do not attribute differences to epoch count alone.',
                                 'Single seed; historical paired test has influenced project development.',
                                 'No model weights were supplied in this result folder; verification recomputes metrics and checks metadata/log consistency, not local weight replay.'],
                packages=dict(previous=load(OLD/'run.json')['packages'],round2=run['packages']))
    for lang in ['test_en','test_kk']:
        reference=read('data/gpu_round2_clean',lang)
        models={name:align_predictions(load(path),reference) for name,path in [
            ('Round2 XLM-R',NEW/f'{lang}_predictions.json'),
            ('Previous XLM-R',OLD/f'{lang}_predictions.json'),
            ('Clean word TF-IDF',ROOT/'risk_tfidf'/f'word_mixed_{lang}_predictions.json')]}
        for name,metrics in [('Round2 XLM-R',load(NEW/'verified_metrics.json')[lang]),
                             ('Previous XLM-R',load(OLD/'verified_metrics.json')[lang]),
                             ('Clean word TF-IDF',load(ROOT/'risk_tfidf/baselines.json')['word_mixed'][lang])]:
            report['metrics'].append(dict(language=lang,model=name,macro_f1=metrics['macro_f1'],
                binary_macro_f1=metrics['binary_macro_f1'],accuracy=metrics['accuracy'],
                scam_recall=metrics['per_class']['SCAM']['recall'],legitimate_recall=metrics['per_class']['LEGITIMATE']['recall']))
        for name in ['Previous XLM-R','Clean word TF-IDF']:
            for binary in [False,True]:
                f=(lambda v:int(v!=0)) if binary else (lambda v:v)
                rows=[dict(family=a['family'],label=f(a['label']),diffusion=f(a['predicted']),mlp=f(b['predicted'])) for a,b in zip(models['Round2 XLM-R'],models[name])]
                result=paired_family_bootstrap(rows,2 if binary else 3)
                result['contrast']='Round2 XLM-R minus '+name
                report['comparisons'][lang+'/'+name+('/binary' if binary else '/three_class')]=result
        old=models['Previous XLM-R'];new=models['Round2 XLM-R']
        report['changes'][lang]=dict(
            corrected=sum(a['predicted']!=a['label'] and b['predicted']==b['label'] for a,b in zip(old,new)),
            regressed=sum(a['predicted']==a['label'] and b['predicted']!=b['label'] for a,b in zip(old,new)),
            changed=sum(a['predicted']!=b['predicted'] for a,b in zip(old,new)))
    write(NEW/'round2_comparison.json',report)
    with (NEW/'round2_comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(report['metrics'][0]));writer.writeheader();writer.writerows(report['metrics'])
    text='ROUND 2 A — VERIFIED RESULT REVIEW\n\n'
    text+=f"Maximum budget: 8 epochs; stopped at epoch {summary['actual_epoch']:.0f}; selected epoch {best['epoch']:.0f}, checkpoint-{best['step']}.\nBest development macro-F1: {best['eval_macro_f1']:.4f}.\n\n"
    for row in report['metrics']:
        text+=f"{row['language']} | {row['model']} | 3-class {row['macro_f1']:.4f} | binary {row['binary_macro_f1']:.4f} | SCAM recall {row['scam_recall']:.2f}\n"
    text+='\nPAIRED FAMILY-BOOTSTRAP INTERVALS (2,000 rounds)\n'
    for name,result in report['comparisons'].items():
        lo,hi=result['ci95'];text+=f'{name}: [{lo:+.4f}, {hi:+.4f}]\n'
    text+='\nINTERPRETATION\nKazakh three-class macro-F1 changes little. Kazakh binary macro-F1 improves versus the previous XLM-R run; its paired-family 95% interval for the difference is [+0.0053, +0.0631]. The binary comparison with clean TF-IDF includes zero, so a win over that baseline is not established. Legitimate false alarms fall from 15 to 8 of 100; merged attacks missed as legitimate fall from 18 to 16 of 200. Strict SCAM recall falls from 25% to 23%: label separation remains weak. The clean word model still has higher three-class macro-F1 in point estimate. These are exploratory, single-seed findings on the historical test.\n\nPROTOCOL LIMITS\n'
    text+='\n'.join(report['protocol_caveats'])+'\n\nRecorded package versions:\n'+json.dumps(report['packages'],indent=2)
    (NEW/'RESULT_REVIEW.txt').write_text(text)
    (NEW/'RESULT_REVIEW.html').write_text('<!doctype html><meta charset="utf-8"><title>Round 2 A review</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}pre{white-space:pre-wrap}</style><pre>'+html.escape(text)+'</pre>')
    print(text)


if __name__=='__main__':main()
