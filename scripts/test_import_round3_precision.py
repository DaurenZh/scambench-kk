"""Synthetic CPU fixtures: no train/test data or model weights are created/read."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import audit_round3_precision as audit
import import_round3_precision as importer
from prepare_round3_bundle import experiment_plan
from train_transformer import development_metrics


def save(path, value):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))


def fixture(root):
    bundle = root/'bundle'; returned = root/'audit'; originals = root/'originals'; bundle.mkdir(); returned.mkdir(); originals.mkdir()
    checks = {}; sources = {}
    for name in audit.FROZEN_SOURCES:
        path=bundle/name; path.write_text('# frozen synthetic fixture\n'); sources[name]=audit.sha(path); checks[name]=sources[name]
    plan=experiment_plan(); save(bundle/'plan.json',plan); checks['plan.json']=audit.sha(bundle/'plan.json')
    rows={part:[dict(id=part+str(i),family='family-'+str(i),label=i,language=language,text='synthetic fixture') for i in range(3)] for part,language in [('dev_en','en'),('dev_silver','kk')]}
    for dataset in audit.RUNS.values():
        folder=bundle/'datasets'/dataset; folder.mkdir(parents=True)
        manifest=dict(classes=audit.CLASSES,sha256={})
        for part,values in rows.items():
            path=folder/(part+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in values));manifest['sha256'][path.name]=audit.sha(path);checks[path.relative_to(bundle).as_posix()]=audit.sha(path)
        save(folder/'manifest.json',manifest);checks[(folder/'manifest.json').relative_to(bundle).as_posix()]=audit.sha(folder/'manifest.json')
    save(bundle/'checksums.json',checks)
    constants=dict(FROZEN_PLAN_SHA=audit.sha(bundle/'plan.json'),FROZEN_CHECKSUMS_SHA=audit.sha(bundle/'checksums.json'),FROZEN_SOURCES=sources,DEV_COUNTS={'dev_en':3,'dev_silver':3})
    environment=dict(torch='2.5.1+cu121',cuda_available=True,gpu='NVIDIA GeForce GTX 1650 Ti',compute_capability=[7,5],default_bf16_query=True,native_bf16=False,native_bf16_query='including_emulation=False',packages={'transformers':'4.46.3','accelerate':'1.1.1','scikit-learn':'1.9.1'})
    master=dict(schema='round3-precision-audit-v1',status='COMPLETED_BF16_AGGREGATES_MATCH_LOGS',plan_sha256=constants['FROZEN_PLAN_SHA'],audit_script_sha256=importer.AUDIT_SCRIPT_SHA,environment=environment,runs={})
    planned={r['id']:r for r in plan['runs']}
    for runid,dataset in audit.RUNS.items():
        folder=originals/runid; folder.mkdir(); dest=returned/runid; dest.mkdir()
        run=dict(planned[runid]);run.update(data='datasets/'+dataset,output='round3_results/'+runid,smoke=False,epochs=8,classes=audit.CLASSES,manifest_sha256=audit.sha(bundle/'datasets'/dataset/'manifest.json'),runner_script_sha256=sources['train_transformer.py'],packages={'torch':'2.5.1+cu121','transformers':'4.46.3','accelerate':'1.1.1','scikit-learn':'1.9.1'},training_protocol=dict(max_steps=1000,eval_strategy='steps',eval_steps=250,save_steps=250,warmup_steps=100,warmup_ratio=0.,learning_rate=2e-5,lr_scheduler_type='linear'))
        summary=dict(completed=True,configured_epochs=8,global_step=1000,actual_optimizer_updates=1000,configured_max_updates=1000,best_model_checkpoint='round3_results/'+runid+'/checkpoint-1000',best_metric=1.)
        resources=dict(training_precision='bf16')
        weights=importer.sha_bytes(runid.encode())
        parts={part:[dict(id=r['id'],family=r['family'],label=r['label'],logits=[4. if j==r['label'] else 0. for j in range(3)]) for r in values] for part,values in rows.items()}
        prior=dict(manifest_sha256=run['manifest_sha256'],classes=audit.CLASSES,model_weights_sha256=weights,best_model_checkpoint=summary['best_model_checkpoint'],partition_selection='dev_only',input_format='contents',context_policy='head_tail',window_overlap=64,window_aggregation='mean logits per conversation',partitions=parts)
        save(folder/'dev_scores.json',prior)
        metric=development_metrics([r['logits'] for p in audit.DEV_NAMES for r in parts[p]],rows['dev_en']+rows['dev_silver'],audit.CLASSES)
        logged={'eval_'+k:v for k,v in metric.items()};logged.update(eval_loss=.1)
        history=[dict(logged,step=1000)]
        for name,obj in [('run.json',run),('training_summary.json',summary),('training_resources.json',resources),('validation_metrics.json',logged),('training_log.json',history)]:save(folder/name,obj)
        fp=copy.deepcopy(prior);fp['precision_provenance']=dict(weights_dtype='float32',origin='reused unchanged valid existing dev_scores.json',forward='Existing exporter without autocast; inferred FP32 from frozen source, not a prior recorded dtype field.',source_sha256=audit.sha(folder/'dev_scores.json'))
        bf=copy.deepcopy(prior);bf['precision_provenance']=dict(weights_dtype='float32',forward='torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)',evaluation_mode=True,gradient_mode='inference_mode in frozen infer_logits',batch_size=1,padding_multiple=8,logit_export_dtype='float32 after forward',native_bf16=False)
        save(dest/'dev_scores_fp32.json',fp);save(dest/'dev_scores_bf16.json',bf)
        comparisons=audit.compare_metrics(metric,logged,constants['DEV_COUNTS'])
        aligned={p:[r['logits'] for r in parts[p]] for p in audit.DEV_NAMES}
        comp=dict(dataset=dataset,source_sha256={n:audit.sha(folder/n) for n in importer.SOURCE_RECORDS},model_weights_sha256=weights,checkpoint=dict(selected_checkpoint='checkpoint-1000',trainer_state_present=True,trainer_state_sha256='d'*64),recorded_training_precision='bf16',recorded_packages=run['packages'],current_packages_match_recorded=True,fp32_existing_source_sha256=audit.sha(folder/'dev_scores.json'),logged_development_metrics=metric,fp32_metrics=metric,bf16_metrics=metric,fp32_vs_logged=comparisons,bf16_vs_logged=comparisons,bf16_vs_fp32_predictions=audit.compare_predictions(aligned,aligned,rows),output_sha256={n:audit.sha(dest/n) for n in ['dev_scores_fp32.json','dev_scores_bf16.json']})
        comp['source_sha256']['config.json']='c'*64;save(dest/'comparison.json',comp);master['runs'][runid]=comp
    master['rankings']={scope:{precision:[dict(run=name,macro_f1=1.) for name in audit.RUNS] for precision in ['logged_trainer','fp32','bf16']} for scope in ['pooled','en','kk']}
    with patch.multiple(audit,**constants):master['source_sha256']=audit.verify_sources(bundle)[2]
    save(returned/'comparison.json',master)
    return bundle,returned,originals,constants


def update_score(returned,runid,mode,change):
    path=returned/runid/('dev_scores_'+mode+'.json');score=audit.load(path);change(score);save(path,score)
    path=returned/runid/'comparison.json';comparison=audit.load(path);comparison['output_sha256']['dev_scores_'+mode+'.json']=audit.sha(returned/runid/('dev_scores_'+mode+'.json'));save(path,comparison)
    path=returned/'comparison.json';master=audit.load(path);master['runs'][runid]=comparison;save(path,master)


class PrecisionImporterTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name)
        self.bundle,self.returned,self.originals,constants=fixture(self.root)
        self.constants=patch.multiple(audit,**constants);self.constants.start()
    def tearDown(self):self.constants.stop();self.temp.cleanup()
    def verify(self):return importer.verify_returned(self.returned,self.bundle,self.originals,rounds=20)
    def test_success_archives_bytes_and_discloses_missing_per_item_identity(self):
        output=self.root/'verified'
        original=pathlib.Path.open
        def guarded(path,*args,**kwargs):
            if path.name.startswith(('train_','test_')) and path.suffix=='.jsonl':raise AssertionError('Training/test data opened')
            return original(path,*args,**kwargs)
        with patch.object(pathlib.Path,'open',guarded):report=importer.import_returned(self.returned,self.bundle,self.originals,output,rounds=20)
        self.assertFalse(report['original_trainer_per_item_identity_established'])
        self.assertFalse(report['model_weights_read']);self.assertFalse(report['test_partitions_read'])
        self.assertIn('no returned result ZIP',report['archive_verification'])
        for name in importer.expected_files():self.assertEqual((self.returned/name).read_bytes(),(output/'returned'/name).read_bytes())
        with self.assertRaisesRegex(ValueError,'fresh versioned'):importer.import_returned(self.returned,self.bundle,self.originals,output)
    def test_frozen_source_and_returned_claim_tampering_rejected(self):
        path=self.bundle/'train_transformer.py';path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'source differs'):self.verify()
    def test_numeric_strings_booleans_and_wrong_ids_rejected_even_after_rehash(self):
        for kind in ['numeric_string','boolean_label','wrong_id']:
            with self.subTest(kind=kind):
                temporary=self.root/kind;temporary.mkdir();bundle,returned,originals,constants=fixture(temporary)
                def change(score):
                    row=score['partitions']['dev_en'][0]
                    if kind=='numeric_string':row['logits'][0]='4.0'
                    elif kind=='boolean_label':row['label']=False
                    else:row['id']='unexpected'
                update_score(returned,'data_base_s42','bf16',change)
                with patch.multiple(audit,**constants),self.assertRaises(ValueError):importer.verify_returned(returned,bundle,originals,rounds=20)
    def test_dtype_or_native_acceleration_claim_changes_rejected(self):
        update_score(self.returned,'data_base_s42','bf16',lambda s:s['precision_provenance'].update(native_bf16=True))
        with self.assertRaisesRegex(ValueError,'native capability'):self.verify()
    def test_original_fp32_values_must_be_preserved(self):
        update_score(self.returned,'data_base_s42','fp32',lambda s:s['partitions']['dev_en'][0]['logits'].__setitem__(0,3.5))
        with self.assertRaisesRegex(ValueError,'FP32 partitions'):self.verify()
    def test_aggregate_or_status_claim_tampering_rejected(self):
        path=self.returned/'comparison.json';master=audit.load(path);master['status']='COMPLETED_WITH_REPRODUCTION_MISMATCH';save(path,master)
        with self.assertRaisesRegex(ValueError,'completed status'):self.verify()
    def test_unknown_test_artifact_rejected_before_read(self):
        path=self.returned/'test_en_predictions.json';path.write_text('must never be consumed')
        with self.assertRaisesRegex(ValueError,'Unexpected audit file'):self.verify()
    def test_output_cannot_modify_source(self):
        with self.assertRaisesRegex(ValueError,'outside all frozen'):importer.import_returned(self.returned,self.bundle,self.originals,self.returned/'nested-output',rounds=20)
        self.assertFalse((self.returned/'nested-output').exists())
    def test_false_metric_claim_rejected_even_when_both_comparisons_agree(self):
        path=self.returned/'data_base_s42/comparison.json';comp=audit.load(path);comp['bf16_metrics']['macro_f1']=.5;save(path,comp)
        path=self.returned/'comparison.json';master=audit.load(path);master['runs']['data_base_s42']=comp;save(path,master)
        with self.assertRaisesRegex(ValueError,'metric/count differs'):self.verify()


if __name__=='__main__':unittest.main()
