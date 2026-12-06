"""Guard max512 returns, real-smoke metadata, compact dev scores and immutability."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import import_round3_long_context as importer
from test_import_round3_role_context import exports_fixture as role_exports_fixture


def exports_fixture():
    exports, metadata, run, summary, rows, raw, environment = role_exports_fixture()
    run.update(input_format='contents', max_length=512)
    summary['best_model_checkpoint']='round3_results/'+importer.RUN+'/checkpoint-1000'
    metadata.update(schema='round3-seed-development-exports-v1',run_id=importer.RUN,
                    sidecar_sha256=importer.SIDECAR_SHA,best_model_checkpoint=summary['best_model_checkpoint'],
                    executed_stage_helper_sha256=importer.HELPER_SHA,
                    frozen_export_helper_sha256=importer.replication.DELIVERED_HELPER_SHA)
    for scores in exports.values():
        scores.update(input_format='contents',best_model_checkpoint=summary['best_model_checkpoint'])
    return exports,metadata,run,summary,rows,raw,environment


def encoded(value):return json.dumps(value).encode('utf-8')


def smoke_fixture():
    spec=dict(id=importer.RUN,group='context',dataset='base',seed=42,model='fixture',model_revision='revision',
              target='risk',variant='mixed',batch_size=1,accumulation=32,optimizer='adafactor',
              max_updates=1000,eval_every_updates=250,warmup_updates=100,learning_rate=2e-5,
              early_stopping_patience=0,save_steps=50,max_length=512,input_format='contents',context_policy='head_tail',window_overlap=64)
    environment=dict(torch='fixture',gpu='fixture',packages={'transformers':'fixture','accelerate':'fixture','scikit-learn':'fixture'})
    run={k:v for k,v in spec.items() if k not in ['id','group','dataset']}
    run.update(command='train',data='datasets/base',output='round3_replication_smoke/'+importer.RUN,
               smoke=True,resume=None,max_updates=2,eval_every_updates=1,warmup_updates=0,
               runner_script_sha256=importer.audit.FROZEN_SOURCES['train_transformer.py'],manifest_sha256='a'*64,
               requested_model_revision=spec['model_revision'],classes=importer.audit.CLASSES,
               packages=dict(environment['packages'],torch=environment['torch']),train_rows=32,dev_rows=16,
               train_windows=32,dev_windows=16,train_truncated=32,dev_truncated=16,train_over_budget=32,dev_over_budget=16,
               training_protocol=dict(max_steps=2,eval_strategy='steps',eval_steps=1,save_steps=1,warmup_steps=0,
                                      warmup_ratio=0.,learning_rate=2e-5,lr_scheduler_type='linear'))
    summary=dict(completed=True,global_step=2,actual_optimizer_updates=2,configured_max_updates=2,
                 stopped_before_budget=False,selection_unit='conversation',best_metric=.7,
                 best_model_checkpoint='round3_replication_smoke/'+importer.RUN+'/checkpoint-2')
    first=dict(step=1,eval_macro_f1=.6);best=dict(step=2,eval_macro_f1=.7)
    history=[first,best,dict(step=2,train_runtime=10.),dict(best)]
    resource=dict(training_precision='bf16',resumed_segment=False,gpu='fixture',peak_allocated_bytes=10,
                  peak_reserved_bytes=20,trainer_runtime_seconds=10.,synchronized_wall_seconds=10.1)
    shape=dict(schema='round3-long-smoke-input-v1',max_length=512,special_tokens=2,
               parts={name:dict(rows=n,max_text_tokens=1000,inputs_at_512=n,max_encoded_length=512)
                      for name,n in [('train',32),('dev',16)]})
    status=dict(schema='round3-long-smoke-status-v1',status='PASSED',sidecar_sha256=importer.SIDECAR_SHA,
                executed_stage_helper_sha256=importer.HELPER_SHA,full_training_allowed=True,
                input_audit_sha256=importer.sha_bytes(encoded(shape)))
    files={'smoke/'+n:encoded(v) for n,v in [('run.json',run),('training_summary.json',summary),
            ('training_resources.json',resource),('training_log.json',history),('validation_metrics.json',best)]}
    files.update({'smoke/SMOKE_INPUT_AUDIT.json':encoded(shape),'smoke_status.json':encoded(status)})
    return files,spec,'a'*64,environment


def edit(files,name,function):
    value=importer.parse(files[name]);function(value);files[name]=encoded(value)


class LongImporterTests(unittest.TestCase):
    def test_both_modes_recompute18_metrics_and_require_saved_contents512(self):
        f=exports_fixture();before=copy.deepcopy(f);m=importer.verify_exports(*f)
        self.assertEqual(m['bf16']['macro_f1'],1.)
        self.assertEqual(len(m['bf16']),18);self.assertEqual(f,before)
        for field,value in [('max_length',256),('input_format','role_tags')]:
            f=exports_fixture();f[2][field]=value
            with self.assertRaisesRegex(ValueError,'max_length512'):importer.verify_exports(*f)

    def test_executed_helper_source_metric_precision_and_model_tamper_rejected(self):
        for kind in ['stage_helper','export_helper','source','metric','native','autocast','weights','checkpoint']:
            with self.subTest(kind=kind):
                f=exports_fixture()
                if kind=='stage_helper':f[1]['executed_stage_helper_sha256']='e'*64
                elif kind=='export_helper':f[1]['frozen_export_helper_sha256']='e'*64
                elif kind=='source':f[1]['source_sha256']['run.json']='e'*64
                elif kind=='metric':f[1]['bf16_metrics']=dict(f[1]['bf16_metrics'],macro_f1=.9)
                elif kind=='native':f[0]['bf16']['precision_provenance']['native_bf16']=True
                elif kind=='autocast':f[0]['bf16']['precision_provenance']['bf16_autocast_enabled']=False
                elif kind=='weights':f[0]['fp32']['model_weights_sha256']='e'*64
                else:f[0]['fp32']['best_model_checkpoint']='foreign/checkpoint-1000'
                with self.assertRaises(ValueError):importer.verify_exports(*f)

    def test_test_rows_bad_ids_labels_nonfinite_and_prompt_fields_rejected(self):
        for kind in ['test','duplicate','family','bool','nan','inf','string','prompt']:
            with self.subTest(kind=kind):
                f=exports_fixture();scores=f[0]['bf16'];row=scores['partitions']['dev_en'][0]
                if kind=='test':scores['partitions']['test_en']=[]
                elif kind=='duplicate':row['id']=scores['partitions']['dev_en'][1]['id']
                elif kind=='family':row['family']='foreign'
                elif kind=='bool':row['label']=False
                elif kind=='nan':row['logits'][0]=float('nan')
                elif kind=='inf':row['logits'][0]=float('inf')
                elif kind=='string':row['logits'][0]='3'
                else:row['messages']=[dict(role='user',content='must not enter export')]
                with self.assertRaises(ValueError):importer.verify_exports(*f)

    def test_complete_two_update_smoke_verifies_both512_phases(self):
        f=smoke_fixture();before=copy.deepcopy(f);report=importer.verify_smoke(*f)
        self.assertEqual(report['updates'],2);self.assertEqual(report['validation_updates'],[1,2])
        self.assertEqual(report['training_cap'],512);self.assertEqual(report['validation_cap'],512)
        self.assertFalse(report['source_tokenization_independently_replayed']);self.assertEqual(f,before)

    def test_failed_missing_or_unmatched_smoke_gate_cannot_permit_full_result(self):
        for field,value in [('status','FAILED_OOM'),('full_training_allowed',False),
                            ('executed_stage_helper_sha256','e'*64),('sidecar_sha256','e'*64),('input_audit_sha256','e'*64)]:
            f=smoke_fixture();edit(f[0],'smoke_status.json',lambda x:x.update({field:value}))
            with self.assertRaisesRegex(ValueError,'passed'):importer.verify_smoke(*f)
        f=smoke_fixture();f[0].pop('smoke_status.json')
        with self.assertRaises(KeyError):importer.verify_smoke(*f)

    def test_smoke_input_phase_or_maximum_tamper_rejected_even_with_rehashed_status(self):
        for phase in ['train','dev']:
            f=smoke_fixture()
            edit(f[0],'smoke/SMOKE_INPUT_AUDIT.json',lambda x:x['parts'][phase].update(max_encoded_length=256))
            digest=importer.sha_bytes(f[0]['smoke/SMOKE_INPUT_AUDIT.json'])
            edit(f[0],'smoke_status.json',lambda x:x.update(input_audit_sha256=digest))
            with self.assertRaisesRegex(ValueError,'capped512'):importer.verify_smoke(*f)

    def test_incomplete_smoke_wrong_schedule_policy_source_and_eval_budget_rejected(self):
        cases=[('smoke/training_summary.json',lambda x:x.update(global_step=1)),
               ('smoke/run.json',lambda x:x.update(max_length=256)),
               ('smoke/run.json',lambda x:x.update(input_format='role_tags')),
               ('smoke/run.json',lambda x:x.update(runner_script_sha256='e'*64)),
               ('smoke/training_resources.json',lambda x:x.update(training_precision='fp16')),
               ('smoke/training_log.json',lambda x:x.__setitem__(0,dict(step=0,eval_macro_f1=.6)))]
        for name,change in cases:
            f=smoke_fixture();edit(f[0],name,change)
            with self.assertRaises(ValueError):importer.verify_smoke(*f)

    def test_exact24_record_inventory_refuses_test_weights_symlinks_before_read(self):
        self.assertEqual(len(importer.expected_files()),24)
        self.assertFalse(any('test_' in name or name.endswith('.jsonl') for name in importer.expected_files()))
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp)
            for name in importer.expected_files():
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
            self.assertEqual(set(importer.returned_files(root)),importer.expected_files())
            (root/'smoke_status.json').unlink()
            with self.assertRaisesRegex(ValueError,'all 24'):importer.returned_files(root)
        for name in ['test_en_predictions.json','model.safetensors']:
            with tempfile.TemporaryDirectory() as temp:
                (pathlib.Path(temp)/name).write_bytes(b'not opened')
                with patch.object(pathlib.Path,'read_bytes',side_effect=AssertionError('Content read')):
                    with self.assertRaisesRegex(ValueError,'Unexpected result file'):importer.returned_files(temp)
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);(root/'target').write_bytes(b'x');(root/'link').symlink_to(root/'target')
            with self.assertRaises(ValueError):importer.returned_files(root)

    def test_sidecar_parent_and_delivered_helper_tamper_rejected(self):
        with self.assertRaisesRegex(ValueError,'sidecar fingerprint'):
            importer.verify_trust({importer.SIDECAR:b'edited'},'missing','missing','missing','missing','missing')
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);tools=root/'tools';tools.mkdir();bundle=root/'bundle';bundle.mkdir()
            content={importer.SIDECAR:b'sidecar','round3_long_context.py':b'helper','20_round3_long_context.ipynb':b'notebook','ROUND3_LONG_CONTEXT_START.txt':b'guide'}
            for name,value in content.items():(tools/name).write_bytes(value)
            (tools/importer.TOOLS_LEDGER).write_text(json.dumps({n:importer.sha_bytes(v) for n,v in content.items()}))
            (bundle/'plan.json').write_bytes(b'parent')
            constants=dict(SIDECAR_SHA=importer.sha_bytes(b'sidecar'),TOOLS_LEDGER_SHA=importer.audit.sha(tools/importer.TOOLS_LEDGER),HELPER_SHA=importer.sha_bytes(b'helper'))
            with patch.multiple(importer,**constants),patch.object(importer.audit,'verify_sources',return_value=({}, {}, {})):
                with self.assertRaisesRegex(ValueError,'parent plan differs'):
                    importer.verify_trust({importer.SIDECAR:b'sidecar','parent_plan.json':b'changed'},bundle,tools,root/'p',root/'r',root/'role')
                (tools/'round3_long_context.py').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError,'tool bytes differ'):
                    importer.verify_trust({importer.SIDECAR:b'sidecar'},bundle,tools,root/'p',root/'r',root/'role')

    def test_output_immutability_before_any_source_read_and_compact_pair_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=pathlib.Path(temp);source=root/'source';source.mkdir();out=root/'out';out.mkdir()
            with patch.object(importer,'verify_returned',side_effect=AssertionError('Source read')):
                with self.assertRaisesRegex(ValueError,'fresh versioned'):
                    importer.import_returned(source,root/'b',root/'t',root/'p',root/'r',root/'role',out)
                with self.assertRaisesRegex(ValueError,'outside frozen'):
                    importer.import_returned(source,root/'b',root/'t',root/'p',root/'r',root/'role',source/'nested')
        rows={part:[dict(id=part+str(i),family='f'+str(i),label=i) for i in range(3)] for part in importer.audit.DEV_NAMES}
        changes=importer.paired_changes(rows,{p:[0,2,0] for p in rows},{p:[1,1,1] for p in rows},'bf16')
        self.assertEqual(len(changes),6)
        self.assertEqual(sum(r['long_context_correct'] and not r['baseline_correct'] for r in changes),2)
        self.assertTrue(all('text' not in r and 'messages' not in r for r in changes))


if __name__=='__main__':unittest.main()
