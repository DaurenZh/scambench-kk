"""CPU-only guards for the prospectively frozen, additive seed stage."""
import copy
import json
import pathlib
import shutil
import statistics
import tempfile
import unittest
from unittest import mock
import zipfile

import replicate_round3 as stage
from prepare_round3_bundle import experiment_plan
from prepare_round3_replication import notebook
from run_round3 import training_arguments as original_training_arguments

ENV=dict(torch='2.5.1+cu121',cuda_runtime='12.1',gpu='fixture GTX',compute_capability=[7,5],
 default_bf16_query=True,native_bf16=False,matmul_allow_tf32=False,cudnn_allow_tf32=True,
 packages={'transformers':'4.46.3','accelerate':'1.1.1','scikit-learn':'1.9.1','numpy':'1.26.4'})


def dump(path,value):
 path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);stage.write(path,value)


def completed(root,spec,best_step=1000):
 folder=root/'round3_results'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
 run={k:v for k,v in spec.items() if k not in ['id','group','dataset','registered_in_parent_plan']}
 run.update(command='train',classes=stage.CLASSES,smoke=False,epochs=8,data='datasets/'+spec['dataset'],output='round3_results/'+spec['id'],
  runner_script_sha256=stage.FROZEN_SOURCES['train_transformer.py'],requested_model_revision=stage.REVISION,
  manifest_sha256=stage.sha(root/'datasets'/spec['dataset']/'manifest.json'),training_protocol=stage.frozen_schedule(),
  packages=dict(torch=ENV['torch'],**{k:ENV['packages'][k] for k in ['transformers','accelerate','scikit-learn']}))
 rows=stage.dev_rows(root,spec);parts={name:[dict(id=r['id'],family=r['family'],label=r['label'],logits=[2. if i==r['label'] else -1. for i in range(3)]) for r in values] for name,values in rows.items()}
 metrics=stage.metric_values(parts,rows);validation={'eval_'+key:value for key,value in metrics.items()}
 validation.update(epoch=2.,eval_loss=.2)
 history=[]
 for step in [250,500,750,1000]:
  record=dict(validation,step=step,epoch=step/500)
  if step!=best_step:record['eval_macro_f1']-=.1
  history.append(record)
 dump(folder/'run.json',run)
 dump(folder/'training_summary.json',dict(completed=True,global_step=1000,configured_epochs=8,configured_max_updates=1000,
   actual_optimizer_updates=1000,stopped_before_budget=False,selection_unit='conversation',best_metric=1.,
   best_model_checkpoint='round3_results\\'+spec['id']+'\\checkpoint-'+str(best_step)))
 dump(folder/'training_resources.json',dict(training_precision='bf16',resumed_segment=False,scope='fixture only'))
 dump(folder/'validation_metrics.json',validation);dump(folder/'training_log.json',history+[dict(step=1000,train_runtime=10.),dict(validation,step=1000)])
 dump(folder/'config.json',{'model_type':'xlm-roberta'});(folder/'console.log').write_text('fixture log')
 (folder/'model.safetensors').write_bytes(b'fixture weights '+spec['id'].encode())
 return metrics


def cached_exports(root,spec):
 folder=root/'round3_results'/spec['id'];run=stage.load(folder/'run.json');summary=stage.load(folder/'training_summary.json')
 rows=stage.dev_rows(root,spec);dest=folder/stage.EXPORT_DIR;dest.mkdir()
 metadata=dict(schema='round3-seed-development-exports-v1',run_id=spec['id'],sidecar_sha256=stage.sha(root/stage.PLAN_NAME),
  model_weights_sha256=stage.sha(folder/'model.safetensors'),manifest_sha256=run['manifest_sha256'],best_model_checkpoint=summary['best_model_checkpoint'],
  environment=ENV,output_sha256={},source_sha256={name:stage.sha(folder/name) for name in stage.ARTIFACTS if name.endswith('.json')})
 for precision in ['fp32','bf16']:
  parts={name:[dict(id=r['id'],family=r['family'],label=r['label'],logits=[2. if i==r['label'] else -1. for i in range(3)]) for r in values] for name,values in rows.items()}
  if precision=='fp32':parts['dev_en'][0]['logits']=[-1.,2.,-1.]
  scores=dict(classes=stage.CLASSES,manifest_sha256=run['manifest_sha256'],model_weights_sha256=metadata['model_weights_sha256'],
   best_model_checkpoint=summary['best_model_checkpoint'],partition_selection='dev_only',input_format='contents',context_policy='head_tail',window_overlap=64,
   precision_provenance=dict(weights_dtype='float32',forward=precision,bf16_autocast_enabled=precision=='bf16',native_bf16=False),partitions=parts)
  filename='dev_scores_'+precision+'.json';dump(dest/filename,scores);metadata['output_sha256'][filename]=stage.sha(dest/filename)
  metadata[precision+'_metrics']=stage.metric_values(parts,rows)
 metadata['bf16_vs_logged']=stage.compare_logged(metadata['bf16_metrics'],stage.load(folder/'validation_metrics.json'))
 metadata['status']='BF16_AGGREGATES_MATCH_LOGS';dump(dest/'EXPORT_MANIFEST.json',metadata)
 return metadata


class ReplicationTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name).resolve()
  parent=experiment_plan();dump(self.root/'plan.json',parent);specs={r['id']:r for r in parent['runs']}
  frozen={}
  for name in stage.FROZEN_SOURCES:
   (self.root/name).write_text('# immutable fixture '+name);frozen[name]=stage.sha(self.root/name)
  datasets={}
  for dataset in ['base','en_plus']:
   folder=self.root/'datasets'/dataset;folder.mkdir(parents=True);hashes={}
   for name in stage.PARTS:
    path=folder/(name+'.jsonl');path.write_text(''.join(json.dumps(dict(id=name+str(i),family='family'+str(i),label=i,text='fixture'))+'\n' for i in range(3)))
    hashes[path.name]=stage.sha(path)
   dump(folder/'manifest.json',dict(classes=stage.CLASSES,sha256=hashes))
   for path in folder.iterdir():datasets[str(path.relative_to(self.root))]=stage.sha(path)
  checks=dict(datasets,**frozen);checks['plan.json']=stage.sha(self.root/'plan.json');dump(self.root/'checksums.json',checks)
  self.patch=mock.patch.multiple(stage,FROZEN_PLAN_SHA=stage.sha(self.root/'plan.json'),FROZEN_CHECKSUMS_SHA=stage.sha(self.root/'checksums.json'),FROZEN_SOURCES=frozen)
  self.patch.start();self.addCleanup(self.patch.stop)
  selected=[]
  for run_id in stage.RUN_IDS:
   if '_base_' in run_id:spec=copy.deepcopy(specs[run_id]);registered=True
   else:
    spec=copy.deepcopy(specs['data_en_plus_s42']);spec.update(id=run_id,group='replication',seed=int(run_id[-1]));registered=False
   spec['registered_in_parent_plan']=registered;selected.append(spec)
  self.specs={r['id']:r for r in selected};seed42={};audited={}
  for dataset in ['base','en_plus']:
   spec=specs['data_'+dataset+'_s42'];metrics=completed(self.root,spec);folder=self.root/'round3_results'/spec['id']
   sources={name:stage.sha(folder/name) for name in ['run.json','training_summary.json','validation_metrics.json','training_log.json','training_resources.json','config.json']}
   seed42[dataset]=dict(id=spec['id'],model_weights_sha256=stage.sha(folder/'model.safetensors'),source_sha256=sources)
   audited[spec['id']]=dict(source_sha256=sources,bf16_vs_logged=dict(all_metrics_match_logged=True,all_aggregate_error_counts_match_logged=True),
      logged_development_metrics=metrics,fp32_metrics=metrics)
  for run_id in ['data_kk_plus_s42','data_both_s42']:
   audited[run_id]=dict(bf16_vs_logged=dict(all_metrics_match_logged=True,all_aggregate_error_counts_match_logged=True))
  audit=dict(status='COMPLETED_BF16_AGGREGATES_MATCH_LOGS',plan_sha256=stage.FROZEN_PLAN_SHA,audit_script_sha256='a'*64,runs=audited,environment=ENV)
  audit_path=self.root/'round3_precision_audit/comparison.json';dump(audit_path,audit)
  sidecar=dict(schema='round3-seed-replication-v1',parent_plan_sha256=stage.FROZEN_PLAN_SHA,runs=selected,frozen_sources=frozen,dataset_sha256=datasets,
    precision_audit=dict(relative_path='round3_precision_audit/comparison.json',sha256=stage.sha(audit_path),audit_script_sha256='a'*64),
    seed42=seed42,environment=ENV,smoke_policy='reuse_verified_completed_seed42_same_configuration')
  dump(self.root/stage.PLAN_NAME,sidecar)
  shutil.copy2(pathlib.Path(stage.__file__),self.root/'replicate_round3.py')
  dump(self.root/stage.TOOLS_CHECKS,{name:stage.sha(self.root/name) for name in ['replicate_round3.py',stage.PLAN_NAME]})
  self.environment=mock.patch.object(stage,'runtime_environment',return_value=copy.deepcopy(ENV));self.environment.start();self.addCleanup(self.environment.stop)
 def tearDown(self):self.temp.cleanup()
 def test_sidecar_reuses_base_ids_and_extends_only_english_additions(self):
  plan,_=stage.verify_stage(self.root)
  self.assertEqual([r['id'] for r in plan['runs']],stage.RUN_IDS)
  self.assertEqual([r['registered_in_parent_plan'] for r in plan['runs']],[True,False,True,False])
  self.assertFalse(any('_both_' in r['id'] for r in plan['runs']))
 def test_training_arguments_match_original_fixed_runner_arguments(self):
  for spec in self.specs.values():
   self.assertEqual(stage.training_arguments(spec,'out'),original_training_arguments(spec,'out'))
   self.assertNotIn('--smoke',stage.training_arguments(spec,'out'))
 def test_new_seed_uses_one_training_child_and_existing_preflight(self):
  spec=self.specs['replicate_base_s0'];calls=[]
  old_smoke=self.root/'round3_replication_smoke'/spec['id'];old_smoke.mkdir(parents=True);(old_smoke/'keep.txt').write_text('preserve')
  def launcher(script,*arguments,**kwargs):calls.append((script,arguments));completed(self.root,spec)
  self.assertEqual(stage.launch_training(self.root,spec['id'],launcher=launcher),'trained')
  self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],'train_transformer.py');self.assertNotIn('--smoke',calls[0][1])
  self.assertEqual((old_smoke/'keep.txt').read_text(),'preserve')
 def test_completed_run_is_verified_and_never_restarted(self):
  spec=self.specs['replicate_en_plus_s0'];completed(self.root,spec);launcher=mock.Mock()
  self.assertEqual(stage.launch_training(self.root,spec['id'],launcher=launcher),'already_completed');launcher.assert_not_called()
 def test_earlier_selected_checkpoint_is_valid_after_full_1000_updates(self):
  spec=self.specs['replicate_base_s0'];completed(self.root,spec,best_step=750)
  _,summary,_=stage.verify_run(self.root,spec)
  self.assertTrue(summary['best_model_checkpoint'].endswith('checkpoint-750'))
 def test_empty_failed_folder_is_preserved_for_inspection(self):
  spec=self.specs['replicate_base_s0'];folder=self.root/'round3_results'/spec['id'];folder.mkdir();launcher=mock.Mock()
  with self.assertRaisesRegex(ValueError,'Existing run preserved'):stage.launch_training(self.root,spec['id'],launcher=launcher)
  with self.assertRaisesRegex(ValueError,'missing/foreign'):stage.launch_training(self.root,spec['id'],resume=True,launcher=launcher)
  self.assertTrue(folder.is_dir());launcher.assert_not_called()
 def test_resume_uses_latest_complete_own_checkpoint_once(self):
  spec=self.specs['replicate_base_s0'];completed(self.root,spec);folder=self.root/'round3_results'/spec['id'];(folder/'training_summary.json').unlink()
  checkpoint=folder/'checkpoint-50';checkpoint.mkdir()
  for name in ['optimizer.pt','scheduler.pt','model.safetensors']:(checkpoint/name).write_bytes(b'fixture')
  dump(checkpoint/'trainer_state.json',dict(global_step=50));calls=[]
  def launcher(script,*arguments,**kwargs):calls.append(arguments);completed(self.root,spec)
  self.assertEqual(stage.launch_training(self.root,spec['id'],resume=True,launcher=launcher),'resumed')
  self.assertEqual(len(calls),1);self.assertEqual(calls[0][calls[0].index('--resume')+1],str(checkpoint))
 def test_nan_or_missing_selected_metrics_are_rejected(self):
  spec=self.specs['replicate_base_s0'];completed(self.root,spec);folder=self.root/'round3_results'/spec['id']
  original=stage.load(folder/'validation_metrics.json');value=dict(original);value.pop('eval_accuracy');dump(folder/'validation_metrics.json',value)
  with self.assertRaisesRegex(ValueError,'Restored validation'):stage.verify_run(self.root,spec)
  dump(folder/'validation_metrics.json',original);summary=stage.load(folder/'training_summary.json');summary['best_metric']=float('nan');dump(folder/'training_summary.json',summary)
  with self.assertRaisesRegex(ValueError,'Restored validation'):stage.verify_run(self.root,spec)
 def test_precision_or_package_substitution_is_rejected(self):
  for update in [dict(native_bf16=True),dict(default_bf16_query=False),dict(torch='different')]:
   env=copy.deepcopy(ENV);env.update(update)
   with self.assertRaises(ValueError):stage.verify_environment(env,ENV)
  spec=self.specs['replicate_base_s0'];completed(self.root,spec);path=self.root/'round3_results'/spec['id']/'training_resources.json';value=stage.load(path);value['training_precision']='fp16';dump(path,value)
  with self.assertRaisesRegex(ValueError,'precision'):stage.verify_run(self.root,spec)
 def test_cached_exports_validate_both_precision_paths_and_preserve_mismatch(self):
  spec=self.specs['replicate_base_s0'];completed(self.root,spec);metadata=cached_exports(self.root,spec);launcher=mock.Mock()
  self.assertEqual(stage.export_development(self.root,spec['id'],launcher)['status'],'BF16_AGGREGATES_MATCH_LOGS');launcher.assert_not_called()
  path=self.root/'round3_results'/spec['id']/stage.EXPORT_DIR/'dev_scores_bf16.json';old=path.read_bytes();path.write_bytes(old+b' ')
  with self.assertRaisesRegex(ValueError,'fingerprint'):stage.export_development(self.root,spec['id'],launcher)
  self.assertEqual(path.read_bytes(),old+b' ')
 def test_summary_keeps_all_three_seeds_and_language_metrics_separate(self):
  before=stage.summarize(self.root,save=False)
  self.assertEqual(before['groups']['base']['missing_selection_seeds'],[0,1]);self.assertEqual(before['groups']['base']['selection_bf16']['macro_f1']['n'],1)
  for spec in self.specs.values():completed(self.root,spec);cached_exports(self.root,spec)
  report=stage.summarize(self.root,save=False)
  for dataset in ['base','en_plus']:
   group=report['groups'][dataset]
   self.assertEqual(group['status'],'complete_three_seeds');self.assertEqual(len(group['selection_bf16']),18)
   self.assertEqual(group['selection_bf16']['kk_macro_f1']['n'],3)
   self.assertEqual(group['selection_bf16']['macro_f1']['sample_sd'],0.)
   self.assertGreater(group['inference_fp32']['macro_f1']['sample_sd'],0.)
   vals=[r['inference_fp32']['macro_f1'] for r in report['runs'] if r['dataset']==dataset]
   self.assertAlmostEqual(group['inference_fp32']['macro_f1']['sample_sd'],statistics.stdev(vals))
 def test_compact_export_excludes_weights_prompts_and_test_artifacts(self):
  spec=self.specs['replicate_base_s0'];completed(self.root,spec);cached_exports(self.root,spec)
  archive=stage.export_results(self.root)
  with zipfile.ZipFile(archive) as result:
   names=result.namelist();self.assertEqual(len(names),len(set(names)))
   self.assertTrue(any(name.endswith('dev_scores_bf16.json') for name in names))
   self.assertFalse(any('safetensors' in name or '.jsonl' in name or 'test_' in name for name in names))
   self.assertIn(stage.PLAN_NAME,names);self.assertIn('parent_plan.json',names)
 def test_complete_coverage_does_not_hide_a_precision_reproduction_mismatch(self):
  for spec in self.specs.values():completed(self.root,spec);cached_exports(self.root,spec)
  spec=self.specs['replicate_base_s0'];folder=self.root/'round3_results'/spec['id'];dest=folder/stage.EXPORT_DIR
  path=dest/'dev_scores_bf16.json';scores=stage.load(path);scores['partitions']['dev_en'][0]['logits']=[-1.,2.,-1.];dump(path,scores)
  metadata=stage.load(dest/'EXPORT_MANIFEST.json');metadata['output_sha256'][path.name]=stage.sha(path)
  metadata['bf16_metrics']=stage.metric_values(scores['partitions'],stage.dev_rows(self.root,spec))
  metadata['bf16_vs_logged']=stage.compare_logged(metadata['bf16_metrics'],stage.load(folder/'validation_metrics.json'))
  metadata['status']='REPRODUCTION_MISMATCH';dump(dest/'EXPORT_MANIFEST.json',metadata)
  report=stage.summarize(self.root,save=False);group=report['groups']['base']
  self.assertEqual(group['status'],'complete_seed_coverage_with_unresolved_precision_mismatch')
  self.assertEqual(group['reproduction_mismatch_run_ids'],['replicate_base_s0'])
  archive=stage.export_results(self.root)
  with zipfile.ZipFile(archive) as result:self.assertIn('replicate_base_s0/EXPORT_MANIFEST.json',result.namelist())
 def test_sources_and_datasets_are_guarded_without_test_reads(self):
  original=pathlib.Path.read_bytes
  def guard(path,*args,**kwargs):
   self.assertFalse(path.name.startswith('test_'))
   return original(path,*args,**kwargs)
  with mock.patch.object(pathlib.Path,'read_bytes',guard):stage.verify_stage(self.root)
  (self.root/'datasets/base/train_en.jsonl').write_text('changed')
  with self.assertRaisesRegex(ValueError,'data differs'):stage.verify_stage(self.root)
 def test_notebook_has_independent_seed_cells_and_no_wrapper_or_installs(self):
  document=notebook();code='\n'.join(''.join(c['source']) for c in document['cells'] if c['cell_type']=='code')
  self.assertNotIn('run_round3(',code);self.assertNotIn('run_logged',code);self.assertNotIn('pip install',code)
  self.assertNotIn('historical-test',code);self.assertIn("if name.endswith('.ipynb')",code)
  for label in ['BASE_S0','EN_PLUS_S0','BASE_S1','EN_PLUS_S1']:self.assertIn('RESUME_'+label+'=False',code)
  self.assertEqual(code.count('launch_training(ROOT,'),4)


if __name__=='__main__':unittest.main()
