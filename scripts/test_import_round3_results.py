"""Guard fixed-budget selection and binary arithmetic without test evaluation."""
import copy
import unittest
from prepare_round3_bundle import experiment_plan
from import_round3_results import verify_run,binary_from_counts


def fixture(best_step=1000):
    spec=experiment_plan()['runs'][0]
    counts={n:{'rows':30,'labels':{'LEGITIMATE':10,'SUSPICIOUS':10,'SCAM':10}} for n in ['train_en','train_silver','dev_en','dev_silver']}
    manifest={'counts':counts,'classes':['LEGITIMATE','SUSPICIOUS','SCAM']}
    run={k:v for k,v in spec.items() if k not in ['id','group','dataset']}
    run.update(command='train',smoke=False,train_rows=60,dev_rows=60,train_windows=60,dev_windows=60,
        manifest_sha256='fixture-manifest',runner_script_sha256='fixture-runner',requested_model_revision=spec['model_revision'],
        training_protocol=dict(max_steps=1000,eval_strategy='steps',eval_steps=250,save_steps=250,warmup_steps=100,warmup_ratio=0.,learning_rate=2e-5,lr_scheduler_type='linear'))
    evaluations=[]
    for step in [250,500,750,1000]:
        f1={250:.5,500:.6,750:.7,1000:.8}[step]
        if best_step==750 and step==750:f1=.85
        row=dict(step=step,epoch=step/500,eval_loss=1-f1)
        for prefix,n in [('eval_',2),('eval_en_',1),('eval_kk_',1)]:
            row.update({prefix+'macro_f1':f1,prefix+'binary_macro_f1':binary_from_counts(n,n,10*n,20*n),
                prefix+'accuracy':.8,prefix+'scam_recall':.8,prefix+'attack_misses':n,prefix+'legitimate_false_alarms':n})
        evaluations.append(row)
    best=next(r for r in evaluations if r['step']==best_step)
    restored=dict(best,step=1000,epoch=2.)
    summary=dict(completed=True,global_step=1000,actual_optimizer_updates=1000,configured_max_updates=1000,
        stopped_before_budget=False,best_metric=best['eval_macro_f1'],best_model_checkpoint='run\\checkpoint-'+str(best_step),actual_epoch=2.)
    resource=dict(peak_allocated_bytes=1000,peak_reserved_bytes=2000,trainer_runtime_seconds=100.,synchronized_wall_seconds=100.1,
        training_precision='bf16',gpu='fixture GPU',resumed_segment=False,scope='fixture, not actual measurements')
    payload={'run.json':run,'training_summary.json':summary,'training_log.json':evaluations+[dict(train_runtime=100.,step=1000),restored],
        'validation_metrics.json':{k:v for k,v in restored.items() if k!='step'},'training_resources.json':resource}
    return payload,spec,manifest


def verify(payload,spec,manifest):return verify_run(payload,spec,manifest,'fixture-manifest','fixture-runner')


class Round3ImportTests(unittest.TestCase):
    def test_full_budget_selected_boundary_and_four_unique_evaluations(self):
        payload,spec,manifest=fixture();result=verify(payload,spec,manifest)
        self.assertEqual(result['updates'],1000);self.assertEqual(result['selected_update'],1000)
        self.assertEqual(len(result['curve']),4)
    def test_restored_earlier_checkpoint_is_not_an_extra_selection_point(self):
        payload,spec,manifest=fixture(best_step=750);result=verify(payload,spec,manifest)
        self.assertEqual(result['selected_checkpoint'],'checkpoint-750')
        self.assertEqual(result['validation']['eval_macro_f1'],.85)
        self.assertEqual(result['curve'][-1]['pooled_f1'],.8)
    def test_changed_budget_protocol_or_fingerprints_are_rejected(self):
        for mutate in [lambda p:p['run.json'].update(max_updates=2000),lambda p:p['run.json'].update(runner_script_sha256='other'),lambda p:p['training_summary.json'].update(global_step=999),lambda p:p['run.json']['training_protocol'].update(warmup_steps=200)]:
            payload,spec,manifest=fixture();mutate(payload)
            with self.assertRaises(ValueError):verify(payload,spec,manifest)
    def test_bad_binary_errors_and_wrong_recorded_f1_are_rejected(self):
        for mutate in [lambda p:p['validation_metrics.json'].update(eval_attack_misses=3),lambda p:p['validation_metrics.json'].update(eval_binary_macro_f1=.99)]:
            payload,spec,manifest=fixture();mutate(payload)
            # Keep restored/selected scalar logs aligned so count arithmetic is exercised.
            values={k:v for k,v in payload['validation_metrics.json'].items() if k.startswith('eval_')}
            payload['training_log.json'][3].update(values);payload['training_log.json'][-1].update(values)
            with self.assertRaises(ValueError):verify(payload,spec,manifest)
    def test_wrong_best_selection_and_extra_evaluation_are_rejected(self):
        payload,spec,manifest=fixture();payload['training_summary.json']['best_model_checkpoint']='run/checkpoint-500'
        with self.assertRaisesRegex(ValueError,'Selected checkpoint'):verify(payload,spec,manifest)
        payload,spec,manifest=fixture();payload['training_log.json'].insert(0,dict(payload['training_log.json'][0],step=100))
        with self.assertRaisesRegex(ValueError,'Evaluation opportunities'):verify(payload,spec,manifest)
    def test_resource_peaks_and_runtime_crosschecks(self):
        for change in [dict(peak_allocated_bytes=3000),dict(trainer_runtime_seconds=99.),dict(synchronized_wall_seconds=float('nan'))]:
            payload,spec,manifest=fixture();payload['training_resources.json'].update(change)
            with self.assertRaises(ValueError):verify(payload,spec,manifest)


if __name__=='__main__':unittest.main()
