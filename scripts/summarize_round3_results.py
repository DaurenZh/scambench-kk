"""Build development-only comparison figures/text from verified returned runs."""
import argparse
import csv
import json
import pathlib
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verified',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/gpu_verified_initial');args=p.parse_args()
    evidence=json.loads((args.verified/'verification.json').read_text());runs={r['id']:r for r in evidence['runs']}
    for name,digest in evidence['source_file_sha256'].items():
        if hashlib.sha256((args.verified/'returned'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Verified source changed: '+name)
    base=runs['data_base_s42'];both=runs['data_both_s42'];colors={'data_base_s42':'#2667A8','data_both_s42':'#087F8C'}
    fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
    for key,label in [('data_base_s42','Base'),('data_both_s42','Expanded')]:
        run=runs[key];points=run['curve'];x=[r['step'] for r in points];color=colors[key]
        axes[0].plot(x,[r['pooled_f1'] for r in points],marker='o',color=color,label=label)
        axes[1].plot(x,[r['en_f1'] for r in points],marker='o',color=color,label=label+' EN')
        axes[1].plot(x,[r['silver_kk_f1'] for r in points],marker='s',linestyle='--',color=color,label=label+' silver KK')
    for ax,title in zip(axes,['Pooled development macro-F1','Development language slices']):
        ax.set(xlabel='Optimizer updates',ylabel='Macro-F1',title=title,xticks=[250,500,750,1000],ylim=(.65,.97));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Round 3: seed 42, fixed 1,000-update budget; development only',fontsize=11)
    for suffix in ['png','pdf']:fig.savefig(args.verified/('development_curves.'+suffix),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
    for ax,key,label in zip(axes,['data_base_s42','data_both_s42'],['Base','Expanded']):
        logs=json.loads((args.verified/'returned'/key/'training_log.json').read_text())
        train=[r for r in logs if 'loss' in r];x=[r['step'] for r in train];y=[r['loss'] for r in train]
        smooth=[sum(y[max(0,i-9):i+1])/len(y[max(0,i-9):i+1]) for i in range(len(y))]
        ax.plot(x,y,color='gray',alpha=.2,linewidth=.6,label='Raw train log (5 updates)')
        ax.plot(x,smooth,color=colors[key],label='Train, trailing 10-record mean')
        curve=runs[key]['curve'];ax.plot([r['step'] for r in curve],[r['loss'] for r in curve],marker='o',color='#B75C18',label='Full development loss')
        ax.set(title=label,xlabel='Optimizer updates',ylabel='Cross-entropy',ylim=(0,1.25));ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Training records and scheduled development evaluations; restored eval excluded',fontsize=10)
    for suffix in ['png','pdf']:fig.savefig(args.verified/('development_loss.'+suffix),dpi=180)
    plt.close(fig)
    with (args.verified/'development_curve.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['run','step','epoch','pooled_f1','en_f1','silver_kk_f1','loss']);writer.writeheader()
        for run in evidence['runs']:
            for point in run['curve']:writer.writerow(dict(run=run['id'],**point))
    b=base['validation'];e=both['validation']
    review=f'''ROUND 3 INITIAL GPU RESULTS — 1 DECEMBER 2026

VERIFIED COMPARISON: DEVELOPMENT ONLY
                                 Base              Expanded
Training rows                    {base['train_rows']:,}            {both['train_rows']:,}
Optimizer updates                1,000             1,000
Selected checkpoint              1000              1000
Pooled development macro-F1       {b['eval_macro_f1']:.4f}            {e['eval_macro_f1']:.4f}
English development macro-F1      {b['eval_en_macro_f1']:.4f}            {e['eval_en_macro_f1']:.4f}
Silver KK development macro-F1    {b['eval_kk_macro_f1']:.4f}            {e['eval_kk_macro_f1']:.4f}
Pooled binary macro-F1            {b['eval_binary_macro_f1']:.4f}            {e['eval_binary_macro_f1']:.4f}
Pooled attack misses              {b['eval_attack_misses']}                {e['eval_attack_misses']}
Pooled legitimate false alarms    {b['eval_legitimate_false_alarms']}                 {e['eval_legitimate_false_alarms']}
Silver KK misses / false alarms   {b['eval_kk_attack_misses']} / {b['eval_kk_legitimate_false_alarms']}             {e['eval_kk_attack_misses']} / {e['eval_kk_legitimate_false_alarms']}
Silver KK SCAM recall             123/147           123/147
Train-loop wall time              {base['resources']['wall_minutes']:.2f} min         {both['resources']['wall_minutes']:.2f} min
Peak allocated                   {base['resources']['allocated_MiB']:.2f} MiB       {both['resources']['allocated_MiB']:.2f} MiB
Peak reserved                    {base['resources']['reserved_MiB']:.0f} MiB          {both['resources']['reserved_MiB']:.0f} MiB

WHAT THIS MEANS
Base leads pooled development macro-F1 by {b['eval_macro_f1']-e['eval_macro_f1']:.4f}; the silver-KK gap is only
{b['eval_kk_macro_f1']-e['eval_kk_macro_f1']:.4f}. The English gap contributes strongly to the pooled outcome.
Pooled macro-F1 averages classes, not languages; the development pool has 1,208 EN
and 399 silver-KK rows. This is one seed, and silver labels lack independent review.
It does not establish that additional data is generally harmful or identify which
addition caused the difference. Training order, sample exposure and source/label
composition differ. Equal updates correspond to {base['actual_epoch']:.3f} vs {both['actual_epoch']:.3f} epochs.

Both curves improve to the final scheduled update, with the lowest validation loss
also at update1000. The selected endpoint is the budget boundary, not evidence of
convergence. More updates could change the comparison, without a guaranteed gain.
Completed runs have ended their LR schedule; a longer-budget experiment should be
predefined and trained as a new matched run, not silently alter a completed resume.

VERIFICATION SCOPE
Returned plans/data audit, dataset manifests, pinned model revision, runner source
hash, requested hyperparameters, update budget, evaluation opportunities, selected
checkpoint and restored validation agree. Four evaluations:250/500/750/1000; the
final restored reevaluation is not an additional selection opportunity. Binary F1
is independently reconstructed from misses/false alarms and manifest supports.
Three-class F1 cannot be recomputed without returned development predictions/logits.
No weights or test artifacts were returned. No test inference was performed here.
These development results cannot be compared directly with old B's .7175 test F1.
Old B remains a separate historical result; no replacement/deployment is claimed.

RESOURCE SCOPE
The records report requested BF16 mixed precision on GTX1650Ti. Native BF16 hardware
support was not established; follow-up captures a capability diagnostic without
changing settings. Allocator peaks cover this Trainer.train segment, including
scheduled validation and loaded weights, but exclude final serialization/test/UI.
These new-run measurements do not fill historical B's missing training peak.

NEXT ACTIONS, SELECTED USING DEVELOPMENT EVIDENCE ONLY
1. Export base/both development logits (--partitions dev_only), preserving test isolation.
2. Complete data_en_plus_s42 and data_kk_plus_s42 at the same fixed1000-update budget.
3. Return all four run records plus development score exports for paired error analysis.
4. Repeat the controlled endpoints across seeds0/1 before a robust general conclusion.
5. Keep human review/fresh gold pending; authored unlabeled candidates are not a test.
Context experiments remain optional and need memory smoke checks;512 tokens may not
fit4GB. Finish the data controls before changing multiple parts of the experiment.
'''
    (args.verified/'RESULT_REVIEW.txt').write_text(review)
    print('Built development-only figures, curve CSV and result review:',args.verified)


if __name__=='__main__':main()
