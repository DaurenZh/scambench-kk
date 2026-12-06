"""Guard compact role returns, explicit precision, identities and paired changes."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import import_round3_role_context as importer
from train_transformer import development_metrics


def exports_fixture():
    rows = {part: [dict(id=part+str(i),family='f'+str(i),label=i,language=language) for i in range(3)]
            for part,language in [('dev_en','en'),('dev_silver','kk')]}
    run = dict(manifest_sha256='a'*64,input_format='role_tags',context_policy='head_tail',window_overlap=64)
    summary = dict(best_model_checkpoint='round3_results/context_roles_base_s42/checkpoint-1000')
    parts = {part: [dict(id=row['id'],family=row['family'],label=row['label'],
                        logits=[3. if j==row['label'] else -1. for j in range(3)]) for row in values]
             for part,values in rows.items()}
    exports = {mode: dict(classes=importer.audit.CLASSES,manifest_sha256=run['manifest_sha256'],model_weights_sha256='b'*64,
                         best_model_checkpoint=summary['best_model_checkpoint'],partition_selection='dev_only',
                         input_format='role_tags',context_policy='head_tail',window_overlap=64,window_aggregation='mean logits per conversation',
                         partitions=copy.deepcopy(parts),precision_provenance=dict(weights_dtype='float32',forward=mode,
                         bf16_autocast_enabled=mode=='bf16',native_bf16=False)) for mode in ['fp32','bf16']}
    values = development_metrics([r['logits'] for part in importer.audit.DEV_NAMES for r in parts[part]],
                                 rows['dev_en']+rows['dev_silver'],importer.audit.CLASSES)
    environment = dict(torch='fixture',cuda_runtime='fixture',gpu='fixture',compute_capability=[7,5],
                       default_bf16_query=True,native_bf16=False,matmul_allow_tf32=False,cudnn_allow_tf32=True,packages={})
    raw = {'run.json':'c'*64}
    metadata = dict(schema='round3-role-context-export-v1',sidecar_sha256=importer.SIDECAR_SHA,
                    manifest_sha256=run['manifest_sha256'],model_weights_sha256='b'*64,best_model_checkpoint=summary['best_model_checkpoint'],
                    environment=environment,source_sha256=dict(raw),fp32_metrics=values,bf16_metrics=values)
    return exports,metadata,run,summary,rows,raw,environment


class RoleImporterTests(unittest.TestCase):
    def test_both_modes_recompute_all18_metrics_without_mutating_schema(self):
        fixture=exports_fixture();before=copy.deepcopy(fixture)
        actual=importer.verify_exports(*fixture)
        self.assertEqual(len(actual['bf16']),18)
        self.assertEqual(actual['bf16']['macro_f1'],1.)
        self.assertEqual(actual['bf16']['attack_misses'],0)
        self.assertEqual(actual['fp32'],actual['bf16'])
        self.assertEqual(fixture,before)

    def test_role_policy_cannot_silently_become_contents_or_longer_context(self):
        for key,value in [('input_format','contents'),('context_policy','sliding_window'),('window_overlap',0)]:
            with self.subTest(key=key):
                f=exports_fixture();f[0]['bf16'][key]=value
                with self.assertRaisesRegex(ValueError,'preprocessing'):importer.verify_exports(*f)
        f=exports_fixture();f[2]['input_format']='contents'
        with self.assertRaisesRegex(ValueError,'retain role_tags'):importer.verify_exports(*f)

    def test_training_labels_or_prompt_metadata_cannot_enter_compact_score_rows(self):
        for key in ['text','messages','expected_risk','decision']:
            f=exports_fixture();f[0]['bf16']['partitions']['dev_en'][0][key]='unallowed'
            with self.assertRaisesRegex(ValueError,'compact'):importer.verify_exports(*f)

    def test_test_rows_invalid_ids_labels_families_and_nonfinite_values_rejected(self):
        for kind in ['test_partition','duplicate','wrong_family','bool_label','string_logit','nan','inf']:
            with self.subTest(kind=kind):
                f=exports_fixture();scores=f[0]['bf16'];row=scores['partitions']['dev_en'][0]
                if kind=='test_partition':scores['partitions']['test_en']=[]
                elif kind=='duplicate':row['id']=scores['partitions']['dev_en'][1]['id']
                elif kind=='wrong_family':row['family']='foreign'
                elif kind=='bool_label':row['label']=False
                elif kind=='string_logit':row['logits'][0]='3'
                elif kind=='nan':row['logits'][0]=float('nan')
                else:row['logits'][0]=float('inf')
                with self.assertRaises(ValueError):importer.verify_exports(*f)

    def test_precision_identity_metrics_and_source_tamper_rejected(self):
        for kind in ['disabled_autocast','native_bf16','weights','checkpoint','source','metric','sidecar']:
            with self.subTest(kind=kind):
                f=exports_fixture()
                if kind=='disabled_autocast':f[0]['bf16']['precision_provenance']['bf16_autocast_enabled']=False
                elif kind=='native_bf16':f[0]['bf16']['precision_provenance']['native_bf16']=True
                elif kind=='weights':f[0]['fp32']['model_weights_sha256']='e'*64
                elif kind=='checkpoint':f[0]['fp32']['best_model_checkpoint']='foreign/checkpoint-1000'
                elif kind=='source':f[1]['source_sha256']['run.json']='e'*64
                elif kind=='metric':f[1]['bf16_metrics']=dict(f[1]['bf16_metrics'],macro_f1=.8)
                else:f[1]['sidecar_sha256']='e'*64
                with self.assertRaises(ValueError):importer.verify_exports(*f)

    def test_parent_and_delivered_tool_tamper_rejected(self):
        with self.assertRaisesRegex(ValueError,'sidecar fingerprint'):
            importer.verify_trust({importer.SIDECAR:b'edited'},'missing','missing','missing','missing')
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);tools=root/'tools';tools.mkdir();bundle=root/'bundle';bundle.mkdir()
            content={importer.SIDECAR:b'sidecar','round3_role_context.py':b'helper','19_round3_role_context.ipynb':b'notebook','ROUND3_ROLE_CONTEXT_START.txt':b'guide'}
            for name,value in content.items():(tools/name).write_bytes(value)
            (tools/importer.TOOLS_LEDGER).write_text(json.dumps({n:importer.sha_bytes(v) for n,v in content.items()}))
            (bundle/'plan.json').write_bytes(b'parent')
            constants=dict(SIDECAR_SHA=importer.sha_bytes(b'sidecar'),TOOLS_LEDGER_SHA=importer.audit.sha(tools/importer.TOOLS_LEDGER),HELPER_SHA=importer.sha_bytes(b'helper'))
            with patch.multiple(importer,**constants),patch.object(importer.audit,'verify_sources',return_value=({}, {}, {})):
                with self.assertRaisesRegex(ValueError,'parent plan differs'):
                    importer.verify_trust({importer.SIDECAR:b'sidecar','parent_plan.json':b'changed'},bundle,tools,root/'p',root/'r')
                (tools/'round3_role_context.py').write_bytes(b'changed helper')
                with self.assertRaisesRegex(ValueError,'tool bytes differ'):
                    importer.verify_trust({importer.SIDECAR:b'sidecar'},bundle,tools,root/'p',root/'r')

    def test_inventory_rejects_test_weights_symlinks_before_reading_contents(self):
        for name in ['test_en_predictions.json','model.safetensors']:
            with tempfile.TemporaryDirectory() as temp:
                path=pathlib.Path(temp)/name;path.write_bytes(b'must not be opened')
                with patch.object(pathlib.Path,'read_bytes',side_effect=AssertionError('Content opened')):
                    with self.assertRaisesRegex(ValueError,'Unexpected result file'):importer.returned_files(temp)
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);(root/'target').write_bytes(b'x');(root/'link').symlink_to(root/'target')
            with self.assertRaises(ValueError):importer.returned_files(root)

    def test_complete_inventory_is_exactly14_records(self):
        self.assertEqual(len(importer.expected_files()),14)
        self.assertFalse(any('test_' in name or name.endswith('.jsonl') for name in importer.expected_files()))
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp)
            for name in importer.expected_files():
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
            actual=importer.returned_files(root)
            self.assertEqual(set(actual),importer.expected_files())
            (root/'summary.json').unlink()
            with self.assertRaisesRegex(ValueError,'all 14'):importer.returned_files(root)

    def test_existing_outputs_and_source_nested_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);source=root/'source';source.mkdir();existing=root/'existing';existing.mkdir()
            with patch.object(importer,'verify_returned',side_effect=AssertionError('Source read')):
                with self.assertRaisesRegex(ValueError,'fresh versioned'):
                    importer.import_returned(source,root/'b',root/'t',root/'p',root/'r',existing)
                with self.assertRaisesRegex(ValueError,'outside frozen'):
                    importer.import_returned(source,root/'b',root/'t',root/'p',root/'r',source/'nested')
            self.assertFalse((source/'nested').exists())

    def test_paired_changes_distinguish_fixes_regressions_and_changed_wrong_class(self):
        rows={part:[dict(id=part+str(i),family='f'+str(i),label=i) for i in range(3)] for part in importer.audit.DEV_NAMES}
        before={part:[0,2,0] for part in rows};after={part:[1,1,1] for part in rows}
        changes=importer.paired_changes(rows,before,after,'bf16')
        self.assertEqual(len(changes),6)
        self.assertEqual(sum(r['role_context_correct'] and not r['baseline_correct'] for r in changes),2)
        self.assertEqual(sum(r['baseline_correct'] and not r['role_context_correct'] for r in changes),2)
        self.assertEqual(sum(not r['baseline_correct'] and not r['role_context_correct'] for r in changes),2)
        self.assertTrue(all('text' not in r and 'messages' not in r for r in changes))


if __name__=='__main__':unittest.main()
