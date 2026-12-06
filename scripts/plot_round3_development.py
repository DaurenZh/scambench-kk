"""Static scientific figures for the verified four-way development analysis."""
import argparse
import json
import pathlib

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--analysis',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/development_fourway')
    args=p.parse_args();out=args.analysis;data=json.loads((out/'analysis.json').read_text())
    variants=['base','en_plus','kk_plus','both'];labels=['Base','+651 EN','+651 KK','+651 EN +651 KK'];x=np.arange(4)
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained',sharey=True)
    for ax,view,title in zip(axes,['pooled','silver_kk'],['Pooled development','Silver Kazakh development']):
        rows={r['variant']:r for r in data['precision_discrepancies'] if r['view']==view}
        original=[rows[v]['logged_selection']['macro_f1'] for v in variants]
        exported=[rows[v]['exported_fp32']['macro_f1'] for v in variants]
        ax.plot(x,original,'o--',color='#2667A8',label='Logged BF16 selection')
        ax.plot(x,exported,'s-',color='#B75C18',label='FP32 score export')
        ax.set(title=title,ylabel='Three-class macro-F1',xticks=x,xticklabels=labels,ylim=(.88,.93));ax.tick_params(axis='x',labelsize=8);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Same saved checkpoints, different numerical paths; one seed, 1,000 updates',fontsize=10)
    for suffix in ['png','pdf']:fig.savefig(out/('selection_vs_export.'+suffix),dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout='constrained')
    names=['en_plus_minus_base','kk_plus_minus_base','both_minus_base'];ticks=['English additions','Kazakh additions','Both additions']
    for ax,view,title in zip(axes,['pooled','silver_kk'],['Pooled development','Silver Kazakh development']):
        for y,name in enumerate(names):
            row=next(r for r in data['comparisons'] if r['view']==view and r['contrast']==name and r['metric']=='macro_f1')
            lo,hi=row['ci95'];delta=row['delta']
            ax.errorbar(delta,y,xerr=[[delta-lo],[hi-delta]],fmt='o',color='#2667A8',capsize=4)
        ax.axvline(0,color='gray',linestyle='--',linewidth=1)
        ax.set(title=title,xlabel='FP32 macro-F1 difference from base',yticks=range(3),yticklabels=ticks);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    fig.suptitle('Exploratory 95% family bootstrap intervals (2,000 draws); selected development, one fitted seed',fontsize=9)
    for suffix in ['png','pdf']:fig.savefig(out/('paired_intervals.'+suffix),dpi=180)
    plt.close(fig)
    print('Saved separate precision-path comparison and paired development intervals:',out)


if __name__=='__main__':main()
