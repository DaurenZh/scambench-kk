"""Create traceable learning curves and score-based metrics from saved artifacts.

No training, new checkpoint selection, test-threshold search or model fitting.
"""
import csv
import hashlib
import json
import pathlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score,average_precision_score,confusion_matrix,
    precision_recall_curve,precision_recall_fscore_support,roc_auc_score,roc_curve)
from combine_risk_models import softmax
from import_gpu_results import align_predictions
from train_transformer import CLASSES,read,write

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/round2_2026-11-24'
OUT=RUNS/'defense_evidence'


def load(p):return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
 OUT.mkdir(exist_ok=True)
 log=load(RUNS/'xlmr_B_verified/training_log.json');summary=load(RUNS/'xlmr_B_verified/training_summary.json')
 train=[r for r in log if 'loss' in r];epochs=[];restored=[];seen=set()
 for r in log:
  if 'eval_loss' not in r:continue
  if r['step'] in seen:restored.append(r)
  else:seen.add(r['step']);epochs.append(r)
 best=max(epochs,key=lambda r:r['eval_macro_f1'])
 assert abs(best['eval_macro_f1']-summary['best_metric'])<1e-10
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
 fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
 x=[r['step'] for r in train];y=[r['loss'] for r in train]
 ax.plot(x,y,color='#9dafc2',alpha=.35,lw=.8,label='Training CE: logged batch averages')
 ax.plot(x,pd.Series(y).rolling(10,min_periods=1).mean(),color='#2667A8',lw=2,label='Training CE: 10-record rolling mean')
 ax.plot([r['step'] for r in epochs],[r['eval_loss'] for r in epochs],'-o',color='#B95B20',label='Epoch validation CE: full development set')
 if restored:ax.scatter([r['step'] for r in restored],[r['eval_loss'] for r in restored],marker='D',s=65,color='#087F8C',label='Restored-best evaluation; not another epoch',zorder=5)
 ax.axvline(best['step'],ls='--',color='#087F8C',lw=1)
 ax.set(xlabel='Optimizer update',ylabel='Cross-entropy loss',title='XLM-R B: training and development loss')
 ax.legend(fontsize=8,loc='upper right');ax.grid(alpha=.15)
 fig.savefig(OUT/'B_training_validation_loss.png',dpi=170);fig.savefig(OUT/'B_training_validation_loss.pdf');plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained')
 ax.plot([r['epoch'] for r in epochs],[r['eval_macro_f1'] for r in epochs],'-o',color='#2667A8',label='Development macro-F1')
 ax.scatter([best['epoch']],[best['eval_macro_f1']],s=100,color='#087F8C',zorder=5,label=f"Selected checkpoint-{best['step']}")
 ax.axvline(best['epoch'],ls='--',color='#087F8C',lw=1)
 ax.set(xlabel='Training epoch (logged fractions)',ylabel='Three-class macro-F1',ylim=(.84,.95),title='XLM-R B: development checkpoint selection')
 ax.grid(alpha=.15);ax.legend(fontsize=9)
 fig.savefig(OUT/'B_validation_macro_f1.png',dpi=170);fig.savefig(OUT/'B_validation_macro_f1.pdf');plt.close(fig)
 with (OUT/'learning_curve_records.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['phase','step','epoch','loss','macro_f1']);w.writeheader()
  for phase,rows in [('train_logged',train),('epoch_validation',epochs),('restored_best_validation',restored)]:
   for r in rows:w.writerow(dict(phase=phase,step=r['step'],epoch=r['epoch'],loss=r.get('loss',r.get('eval_loss')),macro_f1=r.get('eval_macro_f1','')))
 metrics=[];classwise=[];score_metrics={}
 export=load(ROOT/'data/imports/round2_B_diagnostics_results/round2_B_xlmr_scores.json')
 assert export['manifest_sha256']==hashlib.sha256((ROOT/'data/gpu_round2_expanded/manifest.json').read_bytes()).hexdigest()
 for lang in ['test_en','test_kk']:
  rows=read(ROOT/'data/gpu_round2_expanded',lang);y=[r['label'] for r in rows]
  for model,folder,prefix in [('XLM-R B',RUNS/'xlmr_B_verified',''),('Word TF-IDF expanded',RUNS/'risk_tfidf_expanded','word_mixed_')]:
   predrows=align_predictions(load(folder/(prefix+lang+'_predictions.json')),rows);pred=[r['predicted'] for r in predrows]
   precision,recall,f1,_=precision_recall_fscore_support(y,pred,labels=[0,1,2],average='macro',zero_division=0)
   metrics.append(dict(model=model,split=lang,test_n=len(rows),accuracy=accuracy_score(y,pred),macro_precision=precision,macro_recall=recall,macro_f1=f1))
   cp,cr,cf,support=precision_recall_fscore_support(y,pred,labels=[0,1,2],zero_division=0)
   for label,p,r,v,n in zip(CLASSES,cp,cr,cf,support):classwise.append(dict(model=model,split=lang,label=label,precision=p,recall=r,f1=v,support=int(n)))
   if model=='XLM-R B':
    idx={r['id']:r for r in export['partitions'][lang]}
    assert set(idx)=={r['id'] for r in rows}
    for row in rows:assert (idx[row['id']]['family'],idx[row['id']]['label'])==(row['family'],row['label'])
    probs=softmax([idx[r['id']]['logits'] for r in rows]);assert probs.argmax(1).tolist()==pred
    attack=probs[:,1:].sum(1);truth=np.array(y)!=0
    score_metrics[lang]=dict(roc_auc=roc_auc_score(truth,attack),average_precision=average_precision_score(truth,attack),
       positive_label='ATTACK: SUSPICIOUS or SCAM',ranking_score='sum of normalized SUSPICIOUS and SCAM scores',
       pr_auc_definition='average_precision_score; stepwise AP, not trapezoidal PR area',
       primary_binary_decision='merge three-class argmax labels; NOT a separately selected 0.5 aggregate-score threshold',
       calibration='not measured; scores are uncalibrated',test_n=len(rows))
    fpr,tpr,_=roc_curve(truth,attack);pcurve,rcurve,_=precision_recall_curve(truth,attack)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    axes[0].plot(fpr,tpr,color='#2667A8',label=f"ROC-AUC {score_metrics[lang]['roc_auc']:.4f}");axes[0].plot([0,1],[0,1],'--',color='gray',lw=.8)
    axes[0].set(xlabel='False positive rate',ylabel='True positive rate',title=lang+' / attack ROC')
    axes[1].plot(rcurve,pcurve,color='#087F8C',label=f"Average precision {score_metrics[lang]['average_precision']:.4f}")
    axes[1].axhline(truth.mean(),ls='--',color='gray',lw=.8,label='Attack prevalence')
    axes[1].set(xlabel='Recall',ylabel='Precision',title=lang+' / attack PR')
    for a in axes:a.set_xlim(0,1);a.set_ylim(0,1.03);a.legend(fontsize=8);a.grid(alpha=.15)
    fig.savefig(OUT/(lang+'_binary_ranking_curves.png'),dpi=170);plt.close(fig)
    if lang=='test_kk':
     cm=confusion_matrix(y,pred,labels=[0,1,2]);fig,ax=plt.subplots(figsize=(6,4.8),layout='constrained')
     ax.imshow(cm,cmap='Blues',vmin=0,vmax=100)
     for i in range(3):
      for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=18,color='white' if cm[i,j]>60 else '#142D4E')
     ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='Reference',title='XLM-R B / Kazakh test (n=300)')
     fig.savefig(OUT/'B_KK_confusion_matrix.png',dpi=170);plt.close(fig)
 for name,rows in [('classification_metrics.csv',metrics),('per_class_metrics.csv',classwise)]:
  with (OUT/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 runtime=next(r for r in log if 'train_runtime' in r)
 provenance=dict(training_loss_records=len(train),epoch_evaluations=len(epochs),restored_evaluations=len(restored),
    selected_checkpoint=summary['best_model_checkpoint'],training_seconds_logged=runtime['train_runtime'],
    training_time_label='Logged Trainer training runtime; excludes separate final test evaluation.',
    configured_parameter_count=278045955,parameter_count_provenance='Derived earlier from local reference XLM-R base 3-label config; B actual count to be recorded by live demo.',
    xlmr_B_gpu_inference_latency='not measured locally; Windows notebook prepared',training_peak_GPU_memory='not measured',
    smoothing='10 logged training-loss records, backward-looking rolling mean',
    interpretation='Training batch losses and full-development losses have different sample distributions. No causal diagnosis follows from the curves alone.',
    source_log_sha256=hashlib.sha256((RUNS/'xlmr_B_verified/training_log.json').read_bytes()).hexdigest())
 gpu_verification=RUNS/'live_demo/B_measurement_verification.json'
 if gpu_verification.exists():
  received=load(gpu_verification)
  provenance.update(xlmr_B_gpu_inference_latency='Reported Windows benchmark received; identity/input/scope summaries validated. No local CUDA rerun.',
       xlmr_B_inference_memory='Reported allocated/reserved PyTorch inference peaks, including the loaded model.',
       GPU_measurement_source_sha256=received['source_sha256'])
 write(OUT/'training_efficiency_provenance.json',provenance);write(OUT/'binary_score_metrics.json',score_metrics)
 print('Evidence:',OUT);print('Classification rows:',len(metrics),'class-wise rows:',len(classwise));print('Binary ranking:',score_metrics)


if __name__=='__main__':main()
