"""Blinded diagnostic review of persistent development errors; no human answers.

Uses six BF16 exports (BASE/EN+ at seeds 42,0,1), never test partitions or models.
Selection is error-conditioned and is neither a population-quality estimate nor
fresh held-out evaluation. The source labels themselves may need correction.
"""
import argparse
import collections
import hashlib
import json
import math
import pathlib
import random
import re
import zipfile

from prepare_round3_review import ROOT,CLASSES,write_review_package,write
from train_transformer import read
from audit_round3_precision import FROZEN_PLAN_SHA,FROZEN_CHECKSUMS_SHA

DEFAULT=ROOT/'data/experiments/round3_2026-11-30/hard_case_review_v2'
PARTITIONS=('dev_en','dev_silver')
CONDITIONS=('base','en_plus')
SEEDS=(42,0,1)
MANIFEST_HASHES={'base':'251642d3559966f66ed1ff2d11c8b62b7553ac1f06572b2e0dac6fd7d8e314b8',
                 'en_plus':'5efcebf7c0b07268d53f831a934ca168662876383331484a016fdc89a0975ade'}


def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def load(path):return json.loads(pathlib.Path(path).read_text(encoding='utf-8-sig'))
def basename(value):return re.split(r'[\\/]',value)[-1]


def align_export(export,rows,condition,seed):
    if export.get('classes')!=CLASSES or export.get('partition_selection')!='dev_only' or set(export.get('partitions',{}))!=set(PARTITIONS):raise ValueError('Only both development partitions with the fixed classes are permitted')
    if export.get('manifest_sha256')!=MANIFEST_HASHES[condition]:raise ValueError('Score dataset identity differs')
    if re.fullmatch('[0-9a-f]{64}',str(export.get('model_weights_sha256',''))) is None:raise ValueError('Missing model weight fingerprint')
    runid=('data_' if seed==42 else 'replicate_')+condition+'_s'+str(seed)
    checkpoint=re.split(r'[\\/]',str(export.get('best_model_checkpoint','')))
    if len(checkpoint)<2 or checkpoint[-2:]!=[runid,'checkpoint-1000']:raise ValueError('Score condition/seed/selected checkpoint differs')
    if export.get('input_format')!='contents' or export.get('context_policy')!='head_tail' or export.get('window_overlap')!=64 or export.get('window_aggregation')!='mean logits per conversation':raise ValueError('Score preprocessing differs')
    precision=export.get('precision_provenance',{})
    if precision.get('weights_dtype')!='float32' or not ('bf16' in str(precision.get('forward','')).lower() or 'bfloat16' in str(precision.get('forward','')).lower()):raise ValueError('Explicit BF16 export provenance required')
    if precision.get('bf16_autocast_enabled') is False:raise ValueError('BF16 autocast was explicitly disabled')
    aligned={}
    for name in PARTITIONS:
        exported=export['partitions'][name]
        if not isinstance(exported,list):raise ValueError('Invalid score partition')
        index={r.get('id'):r for r in exported}
        if len(index)!=len(exported) or set(index)!={r['id'] for r in rows[name]}:raise ValueError('Score IDs differ from canonical development data')
        aligned[name]={}
        for row in rows[name]:
            item=index[row['id']]
            if item.get('family')!=row['family'] or type(item.get('label')) is not int or item['label']!=row['label']:raise ValueError('Score family/label differs from canonical data')
            values=item.get('logits')
            if not isinstance(values,list) or len(values)!=3 or any(type(v) not in [int,float] or not math.isfinite(v) for v in values):raise ValueError('Expected three finite numerical logits')
            aligned[name][row['id']]=max(range(3),key=lambda i:values[i])
    return aligned


def load_inputs(bundle,precision_root,replication_root):
    bundle=pathlib.Path(bundle);precision_root=pathlib.Path(precision_root);replication_root=pathlib.Path(replication_root)
    if sha(bundle/'plan.json')!=FROZEN_PLAN_SHA or sha(bundle/'checksums.json')!=FROZEN_CHECKSUMS_SHA:raise ValueError('Original frozen bundle identity differs')
    checks=load(bundle/'checksums.json');fingerprints={'plan.json':sha(bundle/'plan.json'),'checksums.json':sha(bundle/'checksums.json')}
    for condition,digest in MANIFEST_HASHES.items():
        name='datasets/'+condition+'/manifest.json'
        if sha(bundle/name)!=digest or checks.get(name)!=digest:raise ValueError('Canonical dataset manifest differs')
        fingerprints[name]=digest
    rows={name:read(bundle/'datasets/base',name) for name in PARTITIONS}
    for name in PARTITIONS:
        relative='datasets/base/'+name+'.jsonl'
        if sha(bundle/relative)!=checks.get(relative):raise ValueError('Canonical development bytes differ')
        fingerprints[relative]=sha(bundle/relative)
    predictions={};sources={}
    for condition in CONDITIONS:
        for seed in SEEDS:
            runid=('data_' if seed==42 else 'replicate_')+condition+'_s'+str(seed)
            path=(precision_root if seed==42 else replication_root)/runid/'dev_scores_bf16.json'
            export=load(path);key=condition+'_s'+str(seed)
            predictions[key]=align_export(export,rows,condition,seed)
            sources[key]={'run_id':runid,'score_sha256':sha(path),'model_weights_sha256':export['model_weights_sha256'],
                          'dataset_manifest_sha256':export['manifest_sha256'],'best_model_checkpoint':export['best_model_checkpoint']}
    return rows,predictions,{'canonical_source_sha256':fingerprints,'six_bf16_exports':sources}


def paired_persistent_errors(rows,predictions):
    """Identify persistent BASE KK errors and exact English counterparts."""
    required={condition+'_s'+str(seed) for condition in CONDITIONS for seed in SEEDS}
    if set(predictions)!=required:raise ValueError('All six condition/seed exports are required')
    en={row['id']:row for row in rows['dev_en']};eligible=[];unpaired=[];cohort=[]
    for kk in rows['dev_silver']:
        if not all(predictions['base_s'+str(seed)]['dev_silver'][kk['id']]!=kk['label'] for seed in SEEDS):continue
        cohort.append(kk)
        source=kk.get('translated_from') or re.sub(r'::kk_mt(?:_round2)?$','',kk['id'])
        counterpart=en.get(source)
        if counterpart is None:
            unpaired.append({'id':kk['id'],'reason':'exact English source ID absent from development'});continue
        if (counterpart['family'],counterpart['label'])!=(kk['family'],kk['label']):raise ValueError('English/Kazakh counterpart family or source label differs')
        eligible.append((counterpart,kk))
    return eligible,cohort,unpaired


def select_pairs(pairs,maximum=12,seed=42):
    if maximum<1:raise ValueError('pairs must be positive')
    rng=random.Random(seed);groups={label:sorted([pair for pair in pairs if pair[1]['label']==label],key=lambda pair:pair[1]['id']) for label in range(3)}
    for group in groups.values():rng.shuffle(group)
    selected=[];families=set()
    while len(selected)<maximum:
        added=False
        for label in range(3):
            group=groups[label]
            while group and group[-1][1]['family'] in families:group.pop()
            if group:
                pair=group.pop();selected.append(pair);families.add(pair[1]['family']);added=True
                if len(selected)==maximum:break
        if not added:break
    rng.shuffle(selected)
    return selected


def clean_messages(row):
    messages=row.get('messages')
    if not isinstance(messages,list) or not messages or any(not isinstance(m,dict) or not isinstance(m.get('content'),str) or m.get('role') not in ['system','user','assistant','tool'] for m in messages):raise ValueError('Exact original role/content messages are required')
    result=[{'role':m['role'],'content':m['content']} for m in messages]
    if '\n'.join(m['content'] for m in result)!=row['text']:raise ValueError('Original messages do not exactly reconstruct model text')
    return result


def public_cases_and_key(selected,predictions):
    cases=[];key=[]
    for i,pair in enumerate(selected,1):
        family=f'hard_case_family_{i:03d}'
        for row in pair:
            language=row['language'];cid=f'hard_case_{i:03d}_{language}';partition='dev_en' if language=='en' else 'dev_silver'
            cases.append({'case_id':cid,'family':family,'language':language,'text':row['text'],'messages':clean_messages(row),
                          'paired_case_id':f'hard_case_{i:03d}_'+('kk' if language=='en' else 'en')})
            details={name:{'predicted':CLASSES[values[partition][row['id']]],'matches_source_label':values[partition][row['id']]==row['label']} for name,values in predictions.items()}
            key.append({'case_id':cid,'source_id':row['id'],'source_family':row['family'],'source_partition':partition,
                        'source_label':CLASSES[row['label']],'model_predictions':details,
                        'selection':'Paired with a Kazakh development row misclassified against its SOURCE label by BASE at seeds 42,0,1.'})
    return cases,key


def prepare_from_inputs(rows,predictions,out,maximum=12,seed=42,source_info=None,reviewer_zip=True):
    out=pathlib.Path(out)
    if out.exists():raise ValueError('Choose a new version; existing review evidence must be preserved')
    eligible,cohort,unpaired=paired_persistent_errors(rows,predictions)
    selected=select_pairs(eligible,maximum,seed);cases,key=public_cases_and_key(selected,predictions)
    manifest=write_review_package(out,cases,key,
        'Development label/translation review: diagnostic sample, NOT a holdout, completed review, data correction or training promotion.',
        {'status':'Independent human judgments unavailable; all answer fields intentionally blank.',
         'sampling':'Seeded diagnostic development sample; not random population sampling.',
         'random_seed':seed,'requested_pairs':maximum,'selected_pairs':len(selected),'shortfall_pairs':max(0,maximum-len(selected)),
         'restrictions':['Source/model labels are coordinator-private.','No model execution, test data access, evaluation promotion or automated annotation occurred.']})
    private={'selection_rule':'Kazakh source-label errors by BASE under BF16 at ALL seeds 42,0,1; paired EN source ID/family/label must match.',
             'persistent_kazakh_rows':len(cohort),'eligible_paired_rows':len(eligible),'eligible_families':len({pair[1]['family'] for pair in eligible}),
             'cohort_source_class_counts':dict(collections.Counter(CLASSES[r['label']] for r in cohort)),
             'selected_source_class_counts':dict(collections.Counter(CLASSES[pair[1]['label']] for pair in selected)),
             'requested_pairs':maximum,'selected_pairs':len(selected),'unpaired':unpaired,
             'cohort':[{'id':r['id'],'family':r['family'],'source_label':CLASSES[r['label']]} for r in cohort],
             'source_info':source_info or {},
             'limits':['Error-conditioned diagnostic sampling cannot estimate population annotation quality or accuracy.',
                       'Source labels are hypotheses for independent review, not validated truth.',
                       'No independent reviewers are currently available; no reviewer identity or answer was fabricated.']}
    write(out/'coordinator_private/selection_audit.json',private)
    if reviewer_zip:
        with zipfile.ZipFile(out/'reviewer_materials.zip','w',zipfile.ZIP_DEFLATED) as archive:
            for name in ['blinded_review.html','cases.jsonl','reviewer_1.csv','reviewer_2.csv','adjudication.csv','manifest.json']:archive.write(out/name,name)
            archive.write(ROOT/'reports/ROUND3_LABELING_GUIDE.txt','reports/ROUND3_LABELING_GUIDE.txt')
    return {'status':manifest['status'],'selected_pairs':len(selected),'items':len(cases),'persistent_kk_errors':len(cohort),
            'eligible_pairs':len(eligible),'shortfall_pairs':max(0,maximum-len(selected)),
            'output':str(out),'scope':'Diagnostic DEVELOPMENT review only; independent human review remains pending.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=pathlib.Path,default=ROOT/'data/round3_gpu_bundle')
    parser.add_argument('--precision-audit',type=pathlib.Path)
    parser.add_argument('--replication-results',type=pathlib.Path)
    parser.add_argument('--out',type=pathlib.Path,default=DEFAULT)
    parser.add_argument('--pairs',type=int,default=12);parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--no-reviewer-zip',action='store_true');args=parser.parse_args()
    if args.out.exists():raise ValueError('Choose a new output version; existing review outputs are immutable')
    rows,predictions,info=load_inputs(args.bundle,args.precision_audit or args.bundle/'round3_precision_audit',
        args.replication_results or args.bundle/'round3_replication_results')
    print(json.dumps(prepare_from_inputs(rows,predictions,args.out,args.pairs,args.seed,info,not args.no_reviewer_zip),indent=2))


if __name__=='__main__':main()
