"""Verify family-coupled development comparisons and export provenance guards."""
import copy
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
from sklearn.metrics import f1_score
from prepare_round3_bundle import experiment_plan
from analyze_round3_development import (CLASSES, CONTRASTS, RUNS, VARIANTS, analyze,
    bootstrap_family_metrics, contrast_summary, family_confusion_counts, load_fourway,
    macro_f1, metrics_from_confusion, sha, validate_score_export)


def dump(path, value):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def fixture(root):
    bundle = root/'bundle'; source = root/'returned'; bundle.mkdir(); source.mkdir()
    plan = experiment_plan(); dump(bundle/'plan.json', plan); dump(source/'plan.json', plan)
    (bundle/'train_transformer.py').write_text('# fixture runner, not executed')
    (bundle/'export_xlmr_scores.py').write_text('# fixture exporter, not executed')
    specs = {r['id']: r for r in plan['runs']}; rows = {}; outputs = {}
    for name in ['dev_en', 'dev_silver']:
        rows[name] = [dict(id=name+':'+str(i).zfill(2), family='shared-family:'+str(i),
                           label=i%3, text='fixture content') for i in range(30)]
    for model, (run_id, variant) in enumerate(zip(RUNS, VARIANTS)):
        dataset = bundle/'datasets'/variant; dataset.mkdir(parents=True)
        counts = {name: {'rows': 30, 'labels': dict(zip(CLASSES, [10, 10, 10]))}
                  for name in ['train_en', 'train_silver', 'dev_en', 'dev_silver']}
        hashes = {}
        for name in rows:
            path = dataset/(name+'.jsonl'); path.write_text(''.join(json.dumps(r)+'\n' for r in rows[name]))
            hashes[path.name] = sha(path)
        dump(dataset/'manifest.json', {'classes': CLASSES, 'counts': counts, 'sha256': hashes})
        spec = specs[run_id]; run = {key: value for key, value in spec.items() if key not in ['id','group','dataset']}
        run.update(command='train', smoke=False, classes=CLASSES, train_rows=60, dev_rows=60, train_windows=60,
                   dev_windows=60, manifest_sha256=sha(dataset/'manifest.json'), runner_script_sha256=sha(bundle/'train_transformer.py'),
                   requested_model_revision=spec['model_revision'], training_protocol=dict(max_steps=1000,
                   eval_strategy='steps', eval_steps=250, save_steps=250, warmup_steps=100, warmup_ratio=0.,
                   learning_rate=2e-5, lr_scheduler_type='linear'))
        scores = dict(classes=CLASSES, manifest_sha256=run['manifest_sha256'], model_weights_sha256=str(model+1)*64,
                      best_model_checkpoint=run_id+'\\checkpoint-1000', partition_selection='dev_only', partitions={},
                      input_format='contents', context_policy='head_tail', window_overlap=64,
                      window_aggregation='mean logits per conversation')
        values = {}
        truth = [] ; predicted = []
        for name in rows:
            reference = rows[name]; labels = np.array([r['label'] for r in reference]); labels[model] = (labels[model]+1)%3
            records = []
            for r, label in zip(reference, labels):
                logits = [-1., -1., -1.]; logits[int(label)] = 2.
                records.append(dict(id=r['id'], family=r['family'], label=r['label'], logits=logits))
            scores['partitions'][name] = records
            _, confusion = family_confusion_counts([r['label'] for r in reference], labels[None, :], [r['family'] for r in reference])
            values[name] = metrics_from_confusion(confusion.sum(axis=0)[0])
            truth.extend(r['label'] for r in reference); predicted.extend(labels.tolist())
        _, confusion = family_confusion_counts(truth, np.asarray(predicted)[None,:], [r['family'] for name in rows for r in rows[name]])
        values['pooled'] = metrics_from_confusion(confusion.sum(axis=0)[0]); outputs[variant] = values
        validation = {'epoch': 2., 'eval_loss': .2}
        for view, prefix in [('pooled','eval_'),('dev_en','eval_en_'),('dev_silver','eval_kk_')]:
            for metric in ['macro_f1','binary_macro_f1','accuracy','scam_recall','attack_misses','legitimate_false_alarms']:
                validation[prefix+metric] = values[view][metric]
        evaluations = []
        for step in [250, 500, 750, 1000]:
            point = dict(validation, step=step, epoch=step/500)
            for prefix in ['eval_', 'eval_en_', 'eval_kk_']:
                point[prefix+'macro_f1'] -= (1000-step)/10000
            evaluations.append(point)
        summary = dict(completed=True, global_step=1000, actual_optimizer_updates=1000, configured_max_updates=1000,
                       stopped_before_budget=False, best_metric=validation['eval_macro_f1'], actual_epoch=2.,
                       best_model_checkpoint=scores['best_model_checkpoint'])
        resources = dict(peak_allocated_bytes=100, peak_reserved_bytes=200, trainer_runtime_seconds=10.,
                         synchronized_wall_seconds=10.1, training_precision='bf16', gpu='fixture', resumed_segment=False, scope='fixture')
        for name, value in [('run.json',run),('training_summary.json',summary),('training_resources.json',resources),
                            ('training_log.json',evaluations+[dict(step=1000,train_runtime=10.),dict(evaluations[-1])]),
                            ('validation_metrics.json',validation),('dev_scores.json',scores)]:
            dump(source/run_id/name, value)
    checks = {str(path.relative_to(bundle)): sha(path) for path in bundle.rglob('*') if path.is_file()}
    dump(bundle/'checksums.json', checks)
    return source, bundle, outputs


class DevelopmentAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = pathlib.Path(self.temp.name)
        self.source, self.bundle, self.expected = fixture(self.root)
    def tearDown(self): self.temp.cleanup()
    def test_family_counts_keep_language_pairs_together(self):
        truth = [0,2,1,2]; predictions = np.array([[0,1,1,2],[0,2,0,2]])
        families, counts = family_confusion_counts(truth,predictions,['shared','shared','other','other'])
        self.assertEqual(families,['other','shared'])
        self.assertEqual(counts[:,0].sum(axis=(1,2)).tolist(),[2,2])
        # Repeating one family repeats both its English/Kazakh rows, not one language alone.
        twice_shared = counts[families.index('shared')]*2
        self.assertEqual(int(twice_shared[0].sum()),4)
        self.assertEqual(int(twice_shared[0,0,0]),2)
        self.assertEqual(int(twice_shared[0,2,1]),2)
    def test_confusion_f1_matches_sklearn_fixed_classes_and_binary_merge(self):
        truth=[0,0,1,1,2,2]; prediction=[0,2,1,0,1,2]
        _, counts=family_confusion_counts(truth,np.array([prediction]),list('abcdef'))
        metrics=metrics_from_confusion(counts.sum(axis=0)[0])
        self.assertAlmostEqual(metrics['macro_f1'],f1_score(truth,prediction,labels=[0,1,2],average='macro'))
        self.assertAlmostEqual(metrics['binary_macro_f1'],f1_score(np.array(truth)>0,np.array(prediction)>0,labels=[0,1],average='macro'))
        self.assertEqual(float(macro_f1(np.diag([5,0,0]))),1/3)
    def test_row_reordering_does_not_change_family_bootstrap(self):
        truth=np.array([0,1,2,0,1,2]); pred=np.array([[0,1,1,0,0,2],[1,1,2,0,1,2]])
        families=['z','a','z','a','x','x']; order=[5,1,3,0,4,2]
        first=family_confusion_counts(truth,pred,families)[1]
        second=family_confusion_counts(truth[order],pred[:,order],[families[i] for i in order])[1]
        np.testing.assert_array_equal(first,second)
        np.testing.assert_array_equal(bootstrap_family_metrics(first,64,42)['macro_f1'],bootstrap_family_metrics(second,64,42)['macro_f1'])
    def test_interaction_is_difference_of_differences(self):
        values=np.array([.70,.74,.73,.80]); draws=np.tile(values,(8,1))
        result=contrast_summary(values,draws,CONTRASTS['interaction'])
        self.assertAlmostEqual(result['delta'],(.80-.74)-(.73-.70))
        self.assertAlmostEqual(result['ci95'][0],.03)
    def test_all_four_recomputed_metrics_match_known_logged_fixture(self):
        report=analyze(self.source,self.bundle,self.root/'analysis',rounds=64)
        for variant in VARIANTS:
            actual=next(r for r in report['metrics'] if r['variant']==variant and r['view']=='pooled')
            self.assertAlmostEqual(actual['macro_f1'],self.expected[variant]['pooled']['macro_f1'])
        self.assertTrue(all(abs(r['export_minus_logged']['macro_f1'])<1e-12 for r in report['precision_discrepancies']))
        self.assertEqual(len(report['comparisons']),42)
        self.assertEqual(report['metrics'][0]['families'],30)
        with self.assertRaisesRegex(ValueError,'fresh versioned'):
            analyze(self.source,self.bundle,self.root/'analysis',rounds=64)
    def test_precision_discrepancy_is_reported_without_rewriting_selection(self):
        path=self.source/RUNS[0]/'dev_scores.json'; payload=json.loads(path.read_text())
        payload['partitions']['dev_en'][5]['logits']=[2.,-1.,-1.]; dump(path,payload)
        report=analyze(self.source,self.bundle,self.root/'precision_analysis',rounds=16)
        item=next(r for r in report['precision_discrepancies'] if r['variant']=='base' and r['view']=='en')
        self.assertNotEqual(item['export_minus_logged']['macro_f1'],0)
        self.assertEqual(report['run_records']['base']['logged_validation']['eval_macro_f1'],self.expected['base']['pooled']['macro_f1'])
    def test_invalid_score_identity_labels_and_nonfinite_values_are_rejected(self):
        rows,predictions,records,_=load_fourway(self.source,self.bundle)
        folder=self.source/RUNS[0]; original=json.loads((folder/'dev_scores.json').read_text())
        run=json.loads((folder/'run.json').read_text()); summary=json.loads((folder/'training_summary.json').read_text())
        for change in [lambda p:p.update(classes=list(reversed(CLASSES))),lambda p:p.update(manifest_sha256='other'),
                       lambda p:p['partitions']['dev_en'][0].update(label=2),
                       lambda p:p['partitions']['dev_en'][0].update(logits=[0,float('nan'),1]),
                       lambda p:p['partitions'].update(test_en=[])]:
            value=copy.deepcopy(original);change(value)
            with self.assertRaises(ValueError):validate_score_export(value,rows,run,summary)
    def test_returned_row_reordering_preserves_alignment(self):
        rows,before,_,_=load_fourway(self.source,self.bundle)
        for run_id in RUNS:
            path=self.source/run_id/'dev_scores.json'; payload=json.loads(path.read_text())
            for name in payload['partitions']:payload['partitions'][name].reverse()
            dump(path,payload)
        _,after,_,_=load_fourway(self.source,self.bundle)
        for variant in VARIANTS:
            for part in ['dev_en','dev_silver']:np.testing.assert_array_equal(before[variant][part],after[variant][part])
    def test_no_historical_test_file_is_opened(self):
        original_bytes=pathlib.Path.read_bytes; original_text=pathlib.Path.read_text
        def guarded_bytes(path,*args,**kwargs):
            self.assertFalse(path.name.startswith('test_'),'Historical test was accessed')
            return original_bytes(path,*args,**kwargs)
        def guarded_text(path,*args,**kwargs):
            self.assertFalse(path.name.startswith('test_'),'Historical test was accessed')
            return original_text(path,*args,**kwargs)
        with mock.patch.object(pathlib.Path,'read_bytes',guarded_bytes),mock.patch.object(pathlib.Path,'read_text',guarded_text):
            load_fourway(self.source,self.bundle)
    def test_changed_plan_runner_or_data_hash_is_rejected(self):
        path=self.bundle/'train_transformer.py';path.write_text('changed runner')
        with self.assertRaisesRegex(ValueError,'fingerprint'):load_fourway(self.source,self.bundle)


if __name__=='__main__': unittest.main()
