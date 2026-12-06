"""Protect error-review blinding, dev-only sources and pending-human boundaries."""
import copy
import csv
import json
import pathlib
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import prepare_round3_error_review as review


def fixture(labels=(0,1,2)):
    rows={name:[] for name in review.PARTITIONS}
    for i,label in enumerate(labels):
        for language,part in [('en','dev_en'),('kk','dev_silver')]:
            identifier='source-'+str(i)+('::kk_mt' if language=='kk' else '')
            text='Unseen fixture content '+language+' '+str(i)
            rows[part].append({'id':identifier,'family':'family-'+str(i),'label':label,'language':language,'text':text,
                               'messages':[{'role':'user','content':text}]})
    predictions={condition+'_s'+str(seed):{part:{row['id']:(row['label']+1)%3 for row in values} for part,values in rows.items()}
                 for condition in review.CONDITIONS for seed in review.SEEDS}
    return rows,predictions


def export_fixture(rows,condition='base',seed=42):
    runid=('data_' if seed==42 else 'replicate_')+condition+'_s'+str(seed)
    return {'classes':review.CLASSES,'partition_selection':'dev_only','manifest_sha256':review.MANIFEST_HASHES[condition],
            'model_weights_sha256':'a'*64,'best_model_checkpoint':'round3_results\\'+runid+'\\checkpoint-1000',
            'input_format':'contents','context_policy':'head_tail','window_overlap':64,'window_aggregation':'mean logits per conversation',
            'precision_provenance':{'weights_dtype':'float32','forward':'bf16','bf16_autocast_enabled':True},
            'partitions':{part:[{'id':r['id'],'family':r['family'],'label':r['label'],'logits':[1,0,0]} for r in values] for part,values in rows.items()}}


class ErrorReviewTests(unittest.TestCase):
    def test_strict_export_align_rejects_test_rows_and_identity_changes(self):
        rows,_=fixture();export=export_fixture(rows)
        self.assertEqual(set(review.align_export(export,rows,'base',42)),set(review.PARTITIONS))
        variants=[]
        bad=copy.deepcopy(export);bad['partitions']['test_kk']=[];variants.append(bad)
        bad=copy.deepcopy(export);bad['partitions']['dev_silver'][0]['family']='other-family';variants.append(bad)
        bad=copy.deepcopy(export);bad['partitions']['dev_en'][0]['label']=True;variants.append(bad)
        bad=copy.deepcopy(export);bad['precision_provenance']['forward']='fp32';variants.append(bad)
        bad=copy.deepcopy(export);bad['best_model_checkpoint']='round3_results/data_base_s0/checkpoint-1000';variants.append(bad)
        for bad in variants:
            with self.assertRaises(ValueError):review.align_export(bad,rows,'base',42)
    def test_cohort_is_intersection_of_three_base_seed_errors(self):
        rows,predictions=fixture()
        predictions['base_s0']['dev_silver'][rows['dev_silver'][0]['id']]=rows['dev_silver'][0]['label']
        paired,cohort,unpaired=review.paired_persistent_errors(rows,predictions)
        self.assertEqual(len(cohort),2);self.assertEqual(len(paired),2);self.assertFalse(unpaired)
        del predictions['en_plus_s1']
        with self.assertRaisesRegex(ValueError,'six'):review.paired_persistent_errors(rows,predictions)
    def test_counterpart_requires_exact_id_family_and_label(self):
        rows,predictions=fixture();rows['dev_en'][0]['family']='mismatch'
        with self.assertRaisesRegex(ValueError,'counterpart family'):review.paired_persistent_errors(rows,predictions)
        rows,predictions=fixture();rows['dev_en'].pop()
        paired,cohort,unpaired=review.paired_persistent_errors(rows,predictions)
        self.assertEqual(len(paired),2);self.assertEqual(len(unpaired),1)
    def test_sparse_classes_and_family_diversity_do_not_force_labels(self):
        rows,predictions=fixture(labels=(2,2))
        eligible,_,_=review.paired_persistent_errors(rows,predictions)
        selected=review.select_pairs(eligible,maximum=12,seed=42)
        self.assertEqual(len(selected),2);self.assertEqual(selected,review.select_pairs(eligible,maximum=12,seed=42))
        duplicated=eligible+[eligible[0]]
        self.assertEqual(len(review.select_pairs(duplicated,maximum=12)),2)
    def test_review_is_blinded_blank_and_not_promoted_to_evaluation(self):
        rows,predictions=fixture(labels=(2,2))
        with tempfile.TemporaryDirectory() as temp:
            out=pathlib.Path(temp)/'review'
            source_info={'six_bf16_exports':{'base_s42':{'run_id':'data_base_s42','model_weights_sha256':'a'*64}}}
            result=review.prepare_from_inputs(rows,predictions,out,source_info=source_info)
            self.assertEqual(result['status'],'PENDING_INDEPENDENT_HUMAN_REVIEW')
            self.assertEqual((result['selected_pairs'],result['items'],result['shortfall_pairs']),(2,4,10))
            public='\n'.join((out/name).read_text() for name in ['blinded_review.html','cases.jsonl','reviewer_1.csv','reviewer_2.csv'])
            for secret in ['source-0','source-1','SCAM','base_s42','model_predictions','source_label']:self.assertNotIn(secret,public)
            for filename in ['reviewer_1.csv','reviewer_2.csv']:
                with (out/filename).open() as stream:answers=list(csv.DictReader(stream))
                self.assertTrue(all(not row['reviewer_id'] and not row['risk_label'] and not row['annotation_source'] for row in answers))
            self.assertFalse((out/'LOCK.json').exists());self.assertFalse(list(out.glob('test_*.jsonl')))
            private=json.loads((out/'coordinator_private/selection_audit.json').read_text())
            self.assertEqual(private['cohort_source_class_counts'],{'SCAM':2})
            with zipfile.ZipFile(out/'reviewer_materials.zip') as archive:
                self.assertFalse(any('coordinator_private' in name for name in archive.namelist()))
                self.assertFalse(any('scores' in name for name in archive.namelist()))
                self.assertIn('reports/ROUND3_LABELING_GUIDE.txt',archive.namelist())
                public_manifest='\n'.join(archive.read(name).decode() for name in archive.namelist())
                for secret in ['data_base_s42','base_s42','error-conditioned','six_bf16_exports','model_weights_sha256','source_info']:
                    self.assertNotIn(secret,public_manifest)
                self.assertEqual(private['source_info'],source_info)
    def test_exact_messages_required_and_existing_evidence_preserved(self):
        rows,predictions=fixture();eligible,_,_=review.paired_persistent_errors(rows,predictions)
        eligible[0][0]['messages'][0]['content']='changed'
        with self.assertRaisesRegex(ValueError,'exactly reconstruct'):review.public_cases_and_key(eligible,predictions)
        with tempfile.TemporaryDirectory() as temp:
            out=pathlib.Path(temp)/'existing';out.mkdir();(out/'keep.txt').write_text('original')
            with self.assertRaisesRegex(ValueError,'preserved'):review.prepare_from_inputs(rows,predictions,out)
            self.assertEqual((out/'keep.txt').read_text(),'original')
    def test_input_loading_works_without_any_train_or_test_file(self):
        rows,_=fixture(labels=(2,))
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);bundle=root/'bundle';bundle.mkdir();checks={};hashes={}
            for condition in review.CONDITIONS:
                folder=bundle/'datasets'/condition;folder.mkdir(parents=True);manifest={'classes':review.CLASSES,'condition':condition,'sha256':{}}
                for part,values in rows.items():
                    path=folder/(part+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in values));manifest['sha256'][path.name]=review.sha(path)
                    checks[str(path.relative_to(bundle))]=review.sha(path)
                path=folder/'manifest.json';path.write_text(json.dumps(manifest));checks[str(path.relative_to(bundle))]=review.sha(path);hashes[condition]=review.sha(path)
            (bundle/'plan.json').write_text('{}');(bundle/'checksums.json').write_text(json.dumps(checks))
            precision=root/'precision';replication=root/'replication'
            with patch.object(review,'MANIFEST_HASHES',hashes):
                for condition in review.CONDITIONS:
                    for seed in review.SEEDS:
                        runid=('data_' if seed==42 else 'replicate_')+condition+'_s'+str(seed)
                        folder=(precision if seed==42 else replication)/runid;folder.mkdir(parents=True)
                        (folder/'dev_scores_bf16.json').write_text(json.dumps(export_fixture(rows,condition,seed)))
                original=pathlib.Path.open;opened=[]
                def guard(path,*args,**kwargs):
                    if path.name.startswith(('train_','test_')) and path.suffix=='.jsonl':raise AssertionError('Non-development data access')
                    opened.append(path.name);return original(path,*args,**kwargs)
                with patch.object(review,'FROZEN_PLAN_SHA',review.sha(bundle/'plan.json')),patch.object(review,'FROZEN_CHECKSUMS_SHA',review.sha(bundle/'checksums.json')),patch.object(pathlib.Path,'open',guard):
                    loaded,predictions,info=review.load_inputs(bundle,precision,replication)
            self.assertEqual(loaded,rows);self.assertEqual(len(predictions),6);self.assertEqual(len(info['six_bf16_exports']),6)


if __name__=='__main__':unittest.main()
