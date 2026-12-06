"""Scientific guards for complete seeds, explicit precision and resumed resources."""
import copy
import hashlib
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import import_round3_replication as importer
from train_transformer import development_metrics


def export_fixture():
    rows={part:[dict(id=part+str(i),family='family-'+str(i),label=i,language=language) for i in range(3)] for part,language in [('dev_en','en'),('dev_silver','kk')]}
    run=dict(manifest_sha256='a'*64,input_format='contents',context_policy='head_tail',window_overlap=64)
    summary=dict(best_model_checkpoint='round3_results/replicate_base_s0/checkpoint-1000')
    parts={part:[dict(r,logits=[4. if j==r['label'] else 0. for j in range(3)]) for r in values] for part,values in rows.items()}
    exports={}
    for mode in ['fp32','bf16']:
        exports[mode]=dict(classes=importer.audit.CLASSES,manifest_sha256=run['manifest_sha256'],model_weights_sha256='b'*64,best_model_checkpoint=summary['best_model_checkpoint'],partition_selection='dev_only',input_format='contents',context_policy='head_tail',window_overlap=64,window_aggregation='mean logits per conversation',partitions=copy.deepcopy(parts),precision_provenance=dict(weights_dtype='float32',forward=mode,bf16_autocast_enabled=mode=='bf16',native_bf16=False))
    environment=dict(torch='fixture',cuda_runtime='fixture',gpu='fixture',compute_capability=[7,5],default_bf16_query=True,native_bf16=False,matmul_allow_tf32=False,cudnn_allow_tf32=True,packages={})
    metrics=development_metrics([r['logits'] for p in ['dev_en','dev_silver'] for r in parts[p]],rows['dev_en']+rows['dev_silver'],importer.audit.CLASSES)
    raw_hashes={'run.json':'c'*64}
    metadata=dict(schema='round3-seed-development-exports-v1',sidecar_sha256='d'*64,manifest_sha256=run['manifest_sha256'],model_weights_sha256='b'*64,best_model_checkpoint=summary['best_model_checkpoint'],environment=environment,source_sha256=raw_hashes,fp32_metrics=metrics,bf16_metrics=metrics)
    return exports,metadata,run,summary,rows,raw_hashes,environment


def seed_entries():
    result=[]
    for dataset,values in [('base',[.8,.9,1.]),('en_plus',[.79,.92,.97])]:
        for seed,value in zip([42,0,1],values):
            metrics={key:value for key in importer.METRICS}
            result.append(dict(dataset=dataset,seed=seed,selection_bf16=metrics,inference_fp32=dict(metrics)))
    return result


class ReplicationImporterTests(unittest.TestCase):
    def verify_export(self,fixture):return importer.verify_exports(*fixture,sidecar_sha='d'*64)
    def test_both_precisions_recompute_all18_metrics_from_only_dev(self):
        result=self.verify_export(export_fixture())
        self.assertEqual(len(result['bf16']),18);self.assertEqual(result['bf16']['macro_f1'],1.)
        self.assertEqual(result['bf16']['attack_misses'],0);self.assertEqual(result['fp32'],result['bf16'])
    def test_forged_export_metrics_and_source_hashes_rejected(self):
        f=export_fixture();f[1]['bf16_metrics']=dict(f[1]['bf16_metrics'],macro_f1=.9)
        with self.assertRaisesRegex(ValueError,'metric/count differs'):self.verify_export(f)
        f=export_fixture();f[1]['source_sha256']={'run.json':'e'*64}
        with self.assertRaisesRegex(ValueError,'source checksum'):self.verify_export(f)
    def test_invalid_labels_logits_ids_or_test_partition_rejected(self):
        for kind in ['string_score','bool_label','duplicate_id','wrong_family','test_partition']:
            with self.subTest(kind=kind):
                f=export_fixture();export=f[0]['bf16'];row=export['partitions']['dev_en'][0]
                if kind=='string_score':row['logits'][0]='4'
                elif kind=='bool_label':row['label']=False
                elif kind=='duplicate_id':row['id']=export['partitions']['dev_en'][1]['id']
                elif kind=='wrong_family':row['family']='foreign'
                else:export['partitions']['test_en']=[]
                with self.assertRaises(ValueError):self.verify_export(f)
    def test_dtype_and_model_identity_changes_rejected(self):
        f=export_fixture();f[0]['bf16']['precision_provenance']['bf16_autocast_enabled']=False
        with self.assertRaisesRegex(ValueError,'forward precision'):self.verify_export(f)
        f=export_fixture();f[0]['fp32']['model_weights_sha256']='e'*64
        with self.assertRaisesRegex(ValueError,'identity'):self.verify_export(f)
    def test_resume_is_same_run_only_and_does_not_prove_fresh_equivalence(self):
        path=r'C:\Users\HP\NLP\round3_results\replicate_base_s0\checkpoint-1'
        result=importer.validate_resume({'resume':path},{'resumed_segment':True},'replicate_base_s0')
        self.assertEqual(result['checkpoint'],'checkpoint-1')
        self.assertFalse(result['optimizer_rng_state_locally_verified']);self.assertFalse(result['fresh_run_numerical_equivalence_established'])
        for bad in [path.replace('replicate_base_s0','smoke'),path.replace('checkpoint-1','checkpoint-1000'),path.replace('checkpoint-1','checkpoint-0'),path.replace('round3_results','round3_results/../smoke'),False]:
            with self.assertRaises(ValueError):importer.validate_resume({'resume':bad},{'resumed_segment':True},'replicate_base_s0')
        with self.assertRaisesRegex(ValueError,'segment disagree'):importer.validate_resume({'resume':path},{'resumed_segment':False},'replicate_base_s0')
        self.assertIsNone(importer.validate_resume({'resume':None},{'resumed_segment':False},'replicate_base_s0'))
    def test_sample_sd_retains_allthree_seeds_and_rejects_missing_or_duplicates(self):
        entries=seed_entries();groups=importer.group_statistics(entries)
        metric=groups['base']['selection_bf16']['macro_f1']
        self.assertAlmostEqual(metric['mean'],.9);self.assertAlmostEqual(metric['sample_sd'],.1);self.assertEqual(metric['n'],3)
        for bad in [entries[:-1],entries+[copy.deepcopy(entries[0])]]:
            with self.assertRaisesRegex(ValueError,'seed coverage'):importer.group_statistics(bad)
        claim=copy.deepcopy(groups);claim['base']['selection_bf16']['macro_f1']['sample_sd']=.081649658
        with self.assertRaisesRegex(ValueError,'metric/count differs'):importer.assert_equal(groups,claim,'summary statistics')
    def test_paired_deltas_match_seed_ids_regardless_of_order(self):
        entries=list(reversed(seed_entries()));value=importer.paired_seed_deltas(entries)['selection_bf16']['macro_f1']
        self.assertEqual(value['seeds'],[42,0,1])
        for actual,want in zip(value['differences'],[-.01,.02,-.03]):self.assertAlmostEqual(actual,want)
        self.assertAlmostEqual(value['mean'],-.02/3)
        self.assertNotIn('ci95',value)
    def test_output_immutability_and_source_protection_before_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);source=root/'source';source.mkdir();output=root/'existing';output.mkdir()
            with self.assertRaisesRegex(ValueError,'fresh versioned'):importer.import_returned(source,root/'b',root/'t',root/'p',output)
            with self.assertRaisesRegex(ValueError,'outside frozen'):importer.import_returned(source,root/'b',root/'t',root/'p',source/'nested')
            self.assertFalse((source/'nested').exists())
    def test_unexpected_test_artifact_rejected_without_reading_content(self):
        with tempfile.TemporaryDirectory() as temp:
            path=pathlib.Path(temp)/'test_en_predictions.json';path.write_text('must not be consumed')
            with patch.object(pathlib.Path,'read_bytes',side_effect=AssertionError('Content opened')):
                with self.assertRaisesRegex(ValueError,'Unexpected file'):importer.returned_files(path.parent)
    def test_sidecar_tamper_rejected_before_any_bundle_access(self):
        with self.assertRaisesRegex(ValueError,'sidecar fingerprint'):importer.verify_trust({importer.SIDECAR:b'edited'},'missing','missing','missing')
    def test_changed_parent_plan_rejected_after_delivered_tool_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);tools=root/'tools';tools.mkdir();bundle=root/'bundle';bundle.mkdir()
            (tools/importer.SIDECAR).write_bytes(b'sidecar');(tools/'replicate_round3.py').write_bytes(b'helper');(tools/'round3_replication_tools_checksums.json').write_text('{}');(bundle/'plan.json').write_bytes(b'parent')
            files={importer.SIDECAR:b'sidecar','parent_plan.json':b'changed parent'}
            constants=dict(SIDECAR_SHA=importer.sha_bytes(b'sidecar'),TOOLS_LEDGER_SHA=importer.audit.sha(tools/'round3_replication_tools_checksums.json'),DELIVERED_HELPER_SHA=importer.sha_bytes(b'helper'))
            with patch.multiple(importer,**constants),patch.object(importer.audit,'verify_sources',return_value=({}, {}, {})):
                with self.assertRaisesRegex(ValueError,'parent plan differs'):importer.verify_trust(files,bundle,tools,root/'precision')


if __name__=='__main__':unittest.main()
