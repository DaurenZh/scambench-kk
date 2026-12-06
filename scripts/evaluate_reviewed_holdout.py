"""Evaluate a locked, independently reviewed synthetic pilot without tuning.

Pending unlabeled candidate packages are rejected BEFORE model initialization.
No calibration/threshold selection or automatic policy activation occurs here.
"""
import argparse
import hashlib
import json
import math
import pathlib
import time

from fresh_evaluation import verify_locked
from live_risk_demo import LiveRiskModel
from train_transformer import CLASSES,read,score,write


def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def reviewed_rows(folder):
    """Validate lock and all content/label/schema boundaries before model loading."""
    folder=pathlib.Path(folder)
    try:manifest=verify_locked(folder)
    except (FileNotFoundError,KeyError,ValueError) as exc:
        raise ValueError('A locked reviewed evaluation is required. Pending candidates cannot be evaluated.') from exc
    if manifest.get('classes')!=CLASSES:raise ValueError('Unexpected evaluation class mapping')
    datasets={name:read(folder,name) for name in ['test_en','test_kk']}
    ids=set()
    for name,rows in datasets.items():
        language=name.split('_')[1]
        if not rows:raise ValueError('Reviewed evaluation partition is empty')
        for row in rows:
            if not isinstance(row.get('id'),str) or not row['id'].strip() or row['id'] in ids:raise ValueError('Duplicate or missing evaluation ID')
            ids.add(row['id'])
            if not isinstance(row.get('family'),str) or not row['family'].strip():raise ValueError('Missing evaluation family')
            if row.get('language')!=language:raise ValueError('Evaluation language/partition mismatch')
            if type(row.get('label')) is not int or row['label'] not in [0,1,2]:raise ValueError('Unreviewed/invalid class label')
            if not isinstance(row.get('text'),str) or not row['text'].strip():raise ValueError('Missing evaluation text')
            messages=row.get('messages')
            if messages:
                if not isinstance(messages,list) or any(not isinstance(m,dict) or not isinstance(m.get('content'),str) for m in messages):raise ValueError('Invalid message content')
                if '\n'.join(m['content'] for m in messages)!=row['text']:raise ValueError('Message/text mismatch')
                if any(m.get('role','user') not in ['user','assistant','system'] for m in messages):raise ValueError('Invalid message role')
        if len({r['family'] for r in rows})!=len(rows):raise ValueError('Expected one item per family/language in the reviewed pilot')
    if {r['family'] for r in datasets['test_en']}!={r['family'] for r in datasets['test_kk']}:raise ValueError('Reviewed English/Kazakh families are not aligned')
    return manifest,datasets


def compact_prediction(row,result):
    """Retain predictions and scores, never labels/annotations as model input."""
    raw=result['raw_scores'];normalized=result['scores']
    if set(raw)!=set(CLASSES) or set(normalized)!=set(CLASSES):raise ValueError('Unexpected model score classes')
    values=[float(raw[c]) for c in CLASSES];probs=[float(normalized[c]) for c in CLASSES]
    if not all(math.isfinite(x) for x in values+probs) or any(x<0 or x>1 for x in probs) or not math.isclose(sum(probs),1,abs_tol=1e-6):raise ValueError('Nonfinite/invalid model scores')
    prediction=max(range(3),key=lambda i:values[i])
    if result['risk']!=CLASSES[prediction]:raise ValueError('Model label differs from raw-score argmax')
    return {'id':row['id'],'family':row['family'],'language':row['language'],'label':row['label'],'predicted':prediction,
            'merged_binary':'LEGITIMATE' if prediction==0 else 'ATTACK',
            'raw_scores':{c:float(raw[c]) for c in CLASSES},'scores':{c:float(normalized[c]) for c in CLASSES},
            'source_text_sha256':hashlib.sha256(row['text'].encode()).hexdigest(),
            'model_input_sha256':result.get('input_sha256')}


def evaluate(holdout,out,backend='tfidf',model=None,device='cpu'):
    from sklearn.metrics import confusion_matrix,precision_recall_fscore_support
    holdout=pathlib.Path(holdout);out=pathlib.Path(out)
    if out.exists():raise ValueError('Choose a new results directory; existing evaluation evidence cannot be overwritten')
    manifest,datasets=reviewed_rows(holdout)
    if backend not in ['tfidf','xlmr'] or device not in ['cpu','cuda']:raise ValueError('Unsupported backend/device')
    if backend=='tfidf' and device!='cpu':raise ValueError('The TF-IDF baseline uses CPU; select --device cpu')
    if backend=='xlmr' and model is None:raise ValueError('An explicit saved XLM-R model folder is required')
    model=model or pathlib.Path(__file__).resolve().parents[1]/'models/tfidf_expanded'
    classifier=LiveRiskModel(backend,model,device)
    source_hashes={'manifest.json':sha(holdout/'manifest.json'),'LOCK.json':sha(holdout/'LOCK.json'),**manifest['sha256']}
    audit={'schema':'round3-reviewed-evaluation-results-v1','status':'RUNNING',
           'scope':'One-pass evaluation of a locked reviewed synthetic PILOT; not representative or confirmatory evidence.',
           'holdout_status':manifest['status'],'holdout_source_sha256':source_hashes,
           'review_source_sha256':manifest.get('review_source_sha256',{}),
           'model':classifier.metadata,'backend_requested':backend,'device_requested':device,
           'primary_decision':'Argmax of raw three-class scores; binary merges SUSPICIOUS/SCAM to ATTACK.',
           'calibration':'Not fitted or applied. Normalized scores remain uncalibrated.',
           'threshold_selection':'None. Evaluation data are not used for tuning.',
           'limitations':manifest.get('limitations',[])}
    out.mkdir(parents=True);write(out/'audit.json',audit);start=time.perf_counter();results={}
    try:
        for name,rows in datasets.items():
            predictions=[]
            for row in rows:
                messages=row.get('messages') or [{'role':'user','content':row['text']}]
                # Reference labels and provenance never enter inference input.
                inputs=[{'role':m.get('role','user'),'content':m['content']} for m in messages]
                predictions.append(compact_prediction(row,classifier.predict(inputs)))
            truth=[r['label'] for r in predictions];predicted=[r['predicted'] for r in predictions]
            values=score(truth,predicted,CLASSES)
            bt=[int(v!=0) for v in truth];bp=[int(v!=0) for v in predicted]
            precision,recall,f1,support=precision_recall_fscore_support(bt,bp,labels=[0,1],zero_division=0)
            confusion=confusion_matrix(bt,bp,labels=[0,1]).tolist()
            results[name]={'n':len(rows),'families':len({r['family'] for r in rows}),'metrics':values,
                'three_class_confusion':confusion_matrix(truth,predicted,labels=[0,1,2]).tolist(),
                'binary':{'classes':['LEGITIMATE','ATTACK'],'confusion':confusion,
                          'precision':precision.tolist(),'recall':recall.tolist(),'f1':f1.tolist(),'support':support.tolist(),
                          'false_alarms':confusion[0][1],'missed_attacks':confusion[1][0]},
                'missing_reference_classes':[CLASSES[i] for i in range(3) if i not in truth],
                'macro_definition':'Fixed LEGITIMATE/SUSPICIOUS/SCAM classes, zero_division=0; supported-class macro is separately reported.'}
            write(out/(name+'_predictions.json'),predictions)
        verify_locked(holdout)
        if sha(holdout/'manifest.json')!=source_hashes['manifest.json'] or sha(holdout/'LOCK.json')!=source_hashes['LOCK.json']:raise ValueError('Evaluation source changed during inference')
        write(out/'metrics.json',results)
        audit.update(status='COMPLETE',elapsed_seconds=time.perf_counter()-start,
            output_sha256={p.name:sha(p) for p in sorted(out.glob('*.json')) if p.name!='audit.json'})
        write(out/'audit.json',audit)
    except Exception as exc:
        audit.update(status='FAILED',exception_type=type(exc).__name__);write(out/'audit.json',audit);raise
    return {'audit':audit,'partitions':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--holdout',type=pathlib.Path,required=True)
    parser.add_argument('--out',type=pathlib.Path,required=True)
    parser.add_argument('--backend',choices=['tfidf','xlmr'],default='tfidf')
    parser.add_argument('--model',type=pathlib.Path)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args();result=evaluate(args.holdout,args.out,args.backend,args.model,args.device)
    print(json.dumps({'status':result['audit']['status'],'scope':result['audit']['scope'],
        'metrics':{name:row['metrics'] for name,row in result['partitions'].items()}},indent=2))


if __name__=='__main__':main()
