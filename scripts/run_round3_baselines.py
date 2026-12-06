"""Execute CPU lexical data ablations on development data only; never open test files."""
import argparse
import collections
import hashlib
import json
import pathlib
import platform
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from train_transformer import CLASSES,read,score,write
from prepare_round3_bundle import variants

ROOT=pathlib.Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=pathlib.Path,default=ROOT/'data/experiments/round3_2026-11-30/cpu_ablations');args=p.parse_args()
    if args.out.exists():raise ValueError('Choose a fresh immutable CPU result destination')
    # Load ONLY training/development. The variant constructor's test guards are not
    # used here, so held reference labels cannot enter development decisions.
    names=['train_en','train_silver','dev_en','dev_silver']
    base={n:read(ROOT/'data/gpu_round2_clean',n) for n in names}
    both={n:read(ROOT/'data/gpu_round2_expanded',n) for n in names}
    extra={n:[r for r in both[n] if r['id'] not in {s['id'] for s in base[n]}] for n in names[:2]}
    for name in names[2:]:
        if base[name]!=both[name]:raise ValueError('Development rows changed')
    args.out.mkdir(parents=True)
    protocol=dict(status='exploratory development-only CPU data ablation',device='cpu',model='Word TF-IDF + LinearSVC',
                  selection='No test files opened. Dev silver inherits source labels; independent semantic review pending.',
                  vectorizer=dict(ngram_range=[1,2],min_df=3,max_features=200000,sublinear_tf=True),svm=dict(C=1,random_state=0),
                  platform=platform.platform(),seed=0,source_manifests={name:hashlib.sha256((ROOT/'data'/name/'manifest.json').read_bytes()).hexdigest() for name in ['gpu_round2_clean','gpu_round2_expanded']})
    write(args.out/'protocol.json',protocol);results={}
    for key,en,kk in [('base',False,False),('en_plus',True,False),('kk_plus',False,True),('both',True,True)]:
        train=base['train_en']+base['train_silver']+(extra['train_en'] if en else [])+(extra['train_silver'] if kk else [])
        start=time.perf_counter();vec=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=200000,sublinear_tf=True)
        x=vec.fit_transform([r['text'] for r in train]);model=LinearSVC(C=1,random_state=0).fit(x,[r['label'] for r in train]);elapsed=time.perf_counter()-start
        metrics={};alllabels=[];allpred=[]
        for name in names[2:]:
            rows=base[name];labels=[r['label'] for r in rows];pred=model.predict(vec.transform([r['text'] for r in rows])).tolist()
            values=score(labels,pred);values.update(attack_misses=sum(a!=0 and b==0 for a,b in zip(labels,pred)),false_alarms=sum(a==0 and b!=0 for a,b in zip(labels,pred)))
            metrics[name]=values;alllabels+=labels;allpred+=pred
        metrics['pooled']=score(alllabels,allpred)
        results[key]=dict(train_rows=len(train),features=len(vec.vocabulary_),fit_wall_seconds=elapsed,device='cpu',metrics=metrics)
        write(args.out/'results.json',results)
        print(key,'rows',len(train),'dev F1',round(metrics['pooled']['macro_f1'],4),'EN',round(metrics['dev_en']['macro_f1'],4),'silver',round(metrics['dev_silver']['macro_f1'],4),flush=True)
    # Coverage audit reads no historical test; full supported reference coverage is
    # already frozen in the model card, and requires new reviewed data to broaden.
    actions=sorted({r['decision'] for r in both['train_en']+both['train_silver']})
    write(args.out/'action_coverage_train_dev.json',dict(status='source-derived action coverage; not human-reviewed policy performance',counts={n:dict(collections.Counter(r['decision'] for r in both[n])) for n in names},actions=actions,
       next_step='Independent reviewed fresh action examples for missing/rare categories; do not auto-generate action gold.'))
    print('Completed development-only CPU ablations:',args.out)


if __name__=='__main__':main()
