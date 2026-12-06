"""Guard paired data controls and explicit fixed-budget execution."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch
from prepare_round3_bundle import variants,with_messages,experiment_plan
from run_round3 import training_arguments,summarize
from train_transformer import argument_parser,validate_arguments,training_protocol,validate_resume_checkpoint


def fixture():
    data={}
    for name in ['train_en','train_silver','dev_en','dev_silver','test_en','test_kk']:
        group='test' if name.startswith('test') else name
        data[name]=[dict(id=name+str(i),family=group+str(i),text=name+' '+str(i),label=i,decision=['engage_legitimate','audit','refuse'][i],language='kk' if name.endswith(('silver','kk')) else 'en') for i in range(3)]
    return data


class BundleTests(unittest.TestCase):
    def test_factorial_variants_change_only_the_requested_addition(self):
        base=fixture();expanded=copy.deepcopy(base)
        for name in ['train_en','train_silver']:
            expanded[name].append(dict(base[name][0],id=name+'-add',family='newpair',text=name+' extra'))
        allsets=variants(base,expanded)
        self.assertEqual([len(allsets[k]['train_en'])+len(allsets[k]['train_silver']) for k in ['base','en_plus','kk_plus','both']],[6,7,7,8])
        for data in allsets.values():
            for name in ['dev_en','dev_silver','test_en','test_kk']:self.assertEqual(data[name],base[name])
        expanded['dev_en'][0]['text']='changed'
        with self.assertRaisesRegex(ValueError,'Held-out'):variants(base,expanded)
    def test_exact_source_boundaries_and_roles_are_required(self):
        row=dict(id='source',text='line one\ninside\nsecond')
        messages=[dict(role='user',content='line one\ninside',secret_annotation='excluded'),dict(role='tool',content='second')]
        result=with_messages(row,({'source':messages},{},{}))
        self.assertEqual([m['role'] for m in result['messages']],['user','tool'])
        self.assertNotIn('secret_annotation',result['messages'][0])
        row['text']='different'
        with self.assertRaisesRegex(ValueError,'changed'):with_messages(row,({'source':messages},{},{}))
    def test_all_gpu_runs_resolve_to_identical_schedules_and_no_early_stop(self):
        protocols=[]
        for run in experiment_plan()['runs']:
            args=argument_parser().parse_args(training_arguments(run,'fixture'))
            validate_arguments(args);protocols.append(training_protocol(args))
            self.assertEqual(args.early_stopping_patience,0)
            self.assertTrue(args.model_revision)
        self.assertTrue(all(p==protocols[0] for p in protocols))
        self.assertEqual(protocols[0]['max_steps'],1000)
        run=experiment_plan()['runs'][0]
        args=argument_parser().parse_args(training_arguments(run,'fixture',smoke=True));validate_arguments(args)
        self.assertEqual(training_protocol(args)['max_steps'],2)
        self.assertEqual(training_protocol(args)['warmup_steps'],0)
    def test_missing_gpu_runs_are_never_reported_as_completed_results(self):
        with tempfile.TemporaryDirectory() as folder:
            result=summarize(pathlib.Path(folder),experiment_plan())
            self.assertEqual(len(result['runs']),11)
            self.assertTrue(all(r['status']=='not_run' for r in result['runs']))
            self.assertFalse(result['replication'])

    def test_resume_rejects_foreign_incomplete_and_mismatched_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root=pathlib.Path(folder);out=root/'full';out.mkdir()
            checkpoint=out/'checkpoint-50';checkpoint.mkdir()
            for name in ['optimizer.pt','scheduler.pt','model.safetensors']:(checkpoint/name).write_bytes(b'fixture')
            (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':50}))
            self.assertEqual(validate_resume_checkpoint(out,checkpoint),checkpoint.resolve())
            with self.assertRaisesRegex(ValueError,'belong'):validate_resume_checkpoint(root/'other',checkpoint)
            (checkpoint/'trainer_state.json').write_text(json.dumps({'global_step':1}))
            with self.assertRaisesRegex(ValueError,'mismatch'):validate_resume_checkpoint(out,checkpoint)
            (checkpoint/'optimizer.pt').unlink()
            with self.assertRaisesRegex(ValueError,'incomplete'):validate_resume_checkpoint(out,checkpoint)

    def test_notebook_launches_one_training_child_and_has_explicit_run_steps(self):
        from prepare_round3_bundle import notebook
        with tempfile.TemporaryDirectory() as folder:
            path=pathlib.Path(folder);notebook(path)
            content=(path/'15_round3_controlled.ipynb').read_text()
            self.assertIn('from run_round3 import main as run_round3',content)
            self.assertNotIn('run_logged',content)
            self.assertIn('data_both_s42',content)


if __name__=='__main__':unittest.main()
