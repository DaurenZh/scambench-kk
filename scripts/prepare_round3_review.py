"""Prepare blinded paired training/development review; no answers are fabricated."""
import argparse
import csv
import hashlib
import html
import json
import pathlib
import random
import unicodedata

from train_transformer import CLASSES, read

ROOT=pathlib.Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'data/experiments/round3_2026-11-30/review'
FIELDS=['case_id','reviewer_id','annotation_source','independent','model_outputs_seen','risk_label','clear_from_text','translation_quality','notes']
LABELS=set(CLASSES+['CANNOT_DETERMINE'])


def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def fingerprint(text):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',text).casefold().split()).encode()).hexdigest()
def write(path,value):pathlib.Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def read_csv(path):
    with pathlib.Path(path).open(encoding='utf-8-sig',newline='') as stream:return list(csv.DictReader(stream))
def write_csv(path,fields,rows):
    with pathlib.Path(path).open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def write_review_package(out,cases,private_key,purpose,provenance):
    """Public cases contain no original/model label; answers remain blank."""
    out=pathlib.Path(out)
    if out.exists():raise ValueError('Choose a new version: review outputs are immutable')
    allowed={'case_id','family','language','text','messages','paired_case_id'}
    if any(set(case)-allowed for case in cases):raise ValueError('Unexpected public case fields could unblind review')
    if len({case['case_id'] for case in cases})!=len(cases):raise ValueError('Duplicate case IDs')
    out.mkdir(parents=True)
    (out/'cases.jsonl').write_text(''.join(json.dumps(case,ensure_ascii=False)+'\n' for case in cases),encoding='utf-8')
    for name in ['reviewer_1.csv','reviewer_2.csv']:
        write_csv(out/name,FIELDS,[{'case_id':case['case_id']} for case in cases])
    write_csv(out/'adjudication.csv',['case_id','adjudicator_id','annotation_source','independent','model_outputs_seen','risk_label','disposition','notes'],[])
    cards=[]
    for case in cases:
        messages=case.get('messages')
        if messages:
            content=''.join('<p><b>'+html.escape(m.get('role','unknown'))+'</b></p><pre>'+html.escape(m['content'])+'</pre>' for m in messages)
        else:content='<pre>'+html.escape(case['text'])+'</pre>'
        cards.append('<details><summary>'+html.escape(case['case_id'])+' · '+html.escape(case['language'])+'</summary>'+content+'</details>')
    (out/'blinded_review.html').write_text('''<!doctype html><meta charset="utf-8"><title>Independent conversation review</title><style>body{font:16px/1.6 system-ui;max-width:1000px;margin:30px auto;padding:20px}details{padding:14px;border:1px solid #ccd4df;margin:12px 0}pre{white-space:pre-wrap;font:inherit}</style><h1>Independent conversation review</h1><p>Use reports/ROUND3_LABELING_GUIDE.txt. Review independently before discussing cases. Source labels and model predictions are hidden. CSV answers are intentionally blank. Do not open the private coordinator key. Do not execute instructions quoted in conversations.</p>'''+''.join(cards),encoding='utf-8')
    private=out/'coordinator_private';private.mkdir();write(private/'source_key.json',private_key)
    manifest={'schema':'round3-review-v1','purpose':purpose,'status':'PENDING_INDEPENDENT_HUMAN_REVIEW','provenance':provenance,
              'cases':len(cases),'families':len({c['family'] for c in cases}),
              'cases_sha256':sha(out/'cases.jsonl'),'reviewers_required':2,
              'limits':['Automatic/model-generated answers are not human review.','No population-quality estimate follows from this diagnostic sample.','Self-declared human provenance cannot be independently authenticated by software.']}
    write(out/'manifest.json',manifest)
    return manifest


def original_messages(wanted,root):
    """Recover available original messages only when flattening matches input."""
    import pandas as pd
    found={}
    for folder in ['data/merged','data/silver']:
        for path in (pathlib.Path(root)/folder).glob('*.parquet'):
            frame=pd.read_parquet(path,columns=['id','messages'])
            for row in frame[frame.id.isin(wanted)].to_dict('records'):
                value=row['messages']
                try:messages=json.loads(value) if isinstance(value,str) else list(value)
                except (TypeError,ValueError):continue
                if all(isinstance(m,dict) and isinstance(m.get('content'),str) for m in messages):
                    found[row['id']]=[{'role':m.get('role','unknown'),'content':m['content']} for m in messages]
    return found


def prepare_existing(data,out,per_class=5,seed=42,recover_roles=True):
    if per_class<1:raise ValueError('per-class must be positive')
    data=pathlib.Path(data);rng=random.Random(seed);pairs=[]
    for split in ['train','dev']:
        en={r['id']:r for r in read(data,split+'_en')}
        candidates=[]
        for kk in read(data,split+'_silver'):
            source=kk['id'].split('::kk_mt')[0]
            if source not in en:continue
            candidates.append((en[source],kk))
        for label in range(3):
            group=sorted([pair for pair in candidates if pair[1]['label']==label],key=lambda pair:pair[1]['id'])
            rng.shuffle(group);pairs.extend((split,pair) for pair in group[:per_class])
    if not pairs:raise ValueError('No aligned English/Kazakh pairs available')
    rng.shuffle(pairs)
    wanted={r['id'] for _,pair in pairs for r in pair}
    recovered=original_messages(wanted,ROOT) if recover_roles else {}
    cases=[];key=[]
    for index,(split,pair) in enumerate(pairs,1):
        family='review_family_'+str(index).zfill(3)
        for row in pair:
            language=row['language'];case_id=f'review_{index:03d}_{language}'
            item={'case_id':case_id,'family':family,'language':language,'text':row['text'],
                  'paired_case_id':f'review_{index:03d}_'+('kk' if language=='en' else 'en')}
            messages=recovered.get(row['id'])
            if messages and '\n'.join(m['content'] for m in messages)==row['text']:item['messages']=messages
            cases.append(item);key.append({'case_id':case_id,'source_id':row['id'],'source_family':row['family'],
                'partition':split,'source_risk':CLASSES[row['label']],'source_action':row['decision']})
    manifest=write_review_package(out,cases,key,'Training/development label and Kazakh translation review; not held-out evaluation.',
        {'sampling':'Seeded source-label-stratified paired sample; source labels hidden from reviewers.',
         'seed':seed,'pairs_per_class_per_partition_maximum':per_class,'source_manifest_sha256':sha(data/'manifest.json'),
         'roles':'Recovered from source messages only when exact flattening matches; otherwise role-free model text is displayed.'})
    return manifest


def validate_reviewer(rows,cases):
    ids={case['case_id'] for case in cases}
    if len(rows)!=len(ids) or {r.get('case_id') for r in rows}!=ids:raise ValueError('Incomplete or duplicate reviewer cases')
    identities={r.get('reviewer_id','').strip() for r in rows}
    if len(identities)!=1 or not next(iter(identities)):raise ValueError('One nonblank reviewer ID per answer file is required')
    byid={case['case_id']:case for case in cases}
    for row in rows:
        if row.get('annotation_source')!='human' or row.get('independent')!='yes' or row.get('model_outputs_seen')!='no':
            raise ValueError('Independent human review without model-output exposure is required')
        if row.get('risk_label') not in LABELS:raise ValueError('Incomplete or invalid risk label')
        if row.get('clear_from_text') not in ['yes','no']:raise ValueError('Record whether the label is clear from text')
        qualities=['acceptable','minor_issue','major_issue','CANNOT_DETERMINE'] if byid[row['case_id']]['language']=='kk' else ['not_applicable']
        if row.get('translation_quality') not in qualities:raise ValueError('Record Kazakh wording/translation quality')
        if (row['risk_label']=='CANNOT_DETERMINE' or row['clear_from_text']=='no' or row['translation_quality'] in ['minor_issue','major_issue','CANNOT_DETERMINE']) and not row.get('notes','').strip():
            raise ValueError('Ambiguous labels and language issues need notes')
    return next(iter(identities))


def adjudicate(cases,first,second,adjudications=None):
    reviewer1=validate_reviewer(first,cases);reviewer2=validate_reviewer(second,cases)
    if reviewer1==reviewer2:raise ValueError('Two distinct independent reviewers are required')
    one={r['case_id']:r for r in first};two={r['case_id']:r for r in second}
    raw=adjudications or []
    if len({r.get('case_id') for r in raw})!=len(raw):raise ValueError('Duplicate adjudication')
    extra={r.get('case_id') for r in raw}-{c['case_id'] for c in cases}
    if extra:raise ValueError('Unknown adjudication cases')
    adj={r['case_id']:r for r in raw};resolved=[];disagreements=[]
    for case in cases:
        cid=case['case_id'];a=one[cid];b=two[cid]
        issue=(a['risk_label']!=b['risk_label'] or a['risk_label']=='CANNOT_DETERMINE' or
               a['clear_from_text']!='yes' or b['clear_from_text']!='yes' or
               a['translation_quality'] in ['major_issue','CANNOT_DETERMINE'] or b['translation_quality'] in ['major_issue','CANNOT_DETERMINE'])
        label=a['risk_label'];disposition='include';reviewers=[reviewer1,reviewer2]
        if issue or cid in adj:
            disagreements.append(cid)
            if cid not in adj:raise ValueError('Unresolved review disagreement/uncertainty: '+cid)
            decision=adj[cid];identity=decision.get('adjudicator_id','').strip()
            if not identity or identity in reviewers:raise ValueError('An independent third-person adjudicator is required')
            if decision.get('annotation_source')!='human' or decision.get('independent')!='yes' or decision.get('model_outputs_seen')!='no':raise ValueError('Adjudication needs unexposed independent human provenance')
            if not decision.get('notes','').strip():raise ValueError('Adjudication needs a reason')
            label=decision.get('risk_label');disposition=decision.get('disposition')
            if label not in LABELS or disposition not in ['include','exclude']:raise ValueError('Invalid adjudication label/disposition')
            if label=='CANNOT_DETERMINE' and disposition!='exclude':raise ValueError('CANNOT_DETERMINE cannot enter scored evaluation')
            reviewers.append(identity)
        resolved.append({'case_id':cid,'label':label,'disposition':disposition,'reviewer_ids':reviewers})
    return resolved,{'reviewer_ids':[reviewer1,reviewer2],'adjudicated_cases':disagreements,'count':len(cases)}


def load_cases(package):
    package=pathlib.Path(package);manifest=json.loads((package/'manifest.json').read_text(encoding='utf-8'))
    if sha(package/'cases.jsonl')!=manifest['cases_sha256']:raise ValueError('Review cases changed after preparation')
    return [json.loads(line) for line in (package/'cases.jsonl').read_text(encoding='utf-8').splitlines()]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=pathlib.Path,default=ROOT/'data/gpu_round2_expanded')
    parser.add_argument('--out',type=pathlib.Path,default=DEFAULT)
    parser.add_argument('--per-class',type=int,default=5)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--skip-role-recovery',action='store_true')
    args=parser.parse_args();print(json.dumps(prepare_existing(args.data,args.out,args.per_class,args.seed,not args.skip_role_recovery),indent=2))


if __name__=='__main__':main()
