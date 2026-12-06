"""CPU guards for required512 smoke, unchanged controls and failed-smoke return."""
import contextlib
import copy
import json
import pathlib
import shutil
import sys
import types
import unittest
from unittest import mock
import zipfile

import round3_long_context as context
import replicate_round3 as seed
import test_round3_replication as fixtures
from prepare_round3_long_context import notebook


class LongContextTests(unittest.TestCase):
 def setUp(self):
  fixtures.ReplicationTests.setUp(self)
  for spec in self.specs.values():fixtures.completed(self.root,spec);fixtures.cached_exports(self.root,spec)
  seed.summarize(self.root)
  baseline=next(r for r in seed.load(self.root/'plan.json')['runs'] if r['id']=='data_base_s42')
  self.spec=dict(baseline,id=context.RUN_ID,group='context',max_length=512)
  old=seed.load(self.root/seed.PLAN_NAME)
  fixtures.dump(self.root/'ROUND3_ROLE_CONTEXT_PLAN.json',dict(schema='fixture-role-plan'))
  role=dict(run_id='context_roles_base_s42',status='BF16_AGGREGATES_MATCH_LOGS',sidecar_sha256=seed.sha(self.root/'ROUND3_ROLE_CONTEXT_PLAN.json'))
  fixtures.dump(self.root/'round3_role_context_summary.json',role)
  plan=dict(schema='round3-long-context-v1',parent_plan_sha256=seed.sha(self.root/'plan.json'),run=self.spec,prior_stage_source_sha256={},
   dataset_sha256={name:digest for name,digest in old['dataset_sha256'].items() if name.startswith('datasets/base/')},
   completed_role=dict(relative_path='round3_role_context_summary.json',sha256=seed.sha(self.root/'round3_role_context_summary.json')),
   completed_replication=dict(relative_path='round3_replication_summary.json',sha256=seed.sha(self.root/'round3_replication_summary.json')),
   precision_audit=old['precision_audit'],baseline=old['seed42']['base'],environment=fixtures.ENV)
  fixtures.dump(self.root/context.PLAN_NAME,plan)
  (self.root/'round3_long_context.py').write_bytes(pathlib.Path(context.__file__).read_bytes())
  self.rehash()
  def private_helper(root):
   # Each private module owns its function globals, exactly as importlib on Windows.
   helper=types.ModuleType('test_private_seed_helper');helper.__file__=seed.__file__
   exec(compile(pathlib.Path(seed.__file__).read_text(),seed.__file__,'exec'),helper.__dict__)
   for name in ['FROZEN_PLAN_SHA','FROZEN_CHECKSUMS_SHA','FROZEN_SOURCES']:setattr(helper,name,copy.deepcopy(getattr(seed,name)))
   helper.runtime_environment=lambda:copy.deepcopy(fixtures.ENV)
   return helper
  self.helper=mock.patch.object(context,'reference_helper',side_effect=private_helper);self.helper.start();self.addCleanup(self.helper.stop)
  self.shape=dict(schema='round3-long-smoke-input-v1',max_length=512,parts={name:dict(max_encoded_length=512,inputs_at_512=3) for name in ['train','dev']})
  self.input=mock.patch.object(context,'smoke_input_audit',return_value=self.shape);self.input.start();self.addCleanup(self.input.stop)
 def tearDown(self):fixtures.ReplicationTests.tearDown(self)
 def rehash(self):fixtures.dump(self.root/context.TOOLS_CHECKS,{name:seed.sha(self.root/name) for name in [context.PLAN_NAME,'round3_long_context.py']})
 def completed_smoke(self):
  fixtures.completed(self.root,self.spec);source=self.root/'round3_results'/context.RUN_ID;target=context.smoke_folder(self.root)
  if target.exists():
   for path in source.iterdir():shutil.move(str(path),str(target/path.name))
   source.rmdir()
  else:target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(source),str(target))
  run=context.load(target/'run.json');run.update(smoke=True,max_updates=2,eval_every_updates=1,warmup_updates=0,train_rows=32,dev_rows=16)
  schedule=seed.frozen_schedule();schedule.update(max_steps=2,eval_steps=1,save_steps=1,warmup_steps=0);run['training_protocol']=schedule
  fixtures.dump(target/'run.json',run)
  summary=context.load(target/'training_summary.json');summary.update(global_step=2,configured_max_updates=2,actual_optimizer_updates=2)
  fixtures.dump(target/'training_summary.json',summary)
  metrics=context.load(target/'validation_metrics.json');fixtures.dump(target/'training_log.json',[dict(metrics,step=step) for step in [1,2]])
 def passed_smoke(self):
  return context.run_smoke(self.root,launcher=lambda *args,**kwargs:self.completed_smoke())
 def test_only_maximum_length_changes_and_role_tags_stay_off(self):
  plan,_=context.verify_stage(self.root)
  baseline=next(r for r in seed.load(self.root/'plan.json')['runs'] if r['id']=='data_base_s42')
  self.assertEqual({key for key in baseline if baseline[key]!=plan['run'][key]},{'id','group','max_length'})
  self.assertEqual(plan['run']['input_format'],'contents')
  plan['run']['input_format']='role_tags';fixtures.dump(self.root/context.PLAN_NAME,plan);self.rehash()
  with self.assertRaisesRegex(ValueError,'Only max_length'):context.verify_stage(self.root)
 def test_full_training_rejects_missing_or_failed_smoke(self):
  launcher=mock.Mock()
  with self.assertRaises((ValueError,FileNotFoundError)):context.train_context(self.root,launcher=launcher)
  launcher.assert_not_called()
 def test_smoke_uses_one_direct_child_and_both_long_input_phases(self):
  calls=[]
  def launch(script,*args,**kwargs):calls.append((script,args));self.completed_smoke()
  self.assertTrue(context.run_smoke(self.root,launcher=launch));self.assertEqual(len(calls),1)
  script,args=calls[0];self.assertEqual(script,'train_transformer.py');self.assertIn('--smoke',args)
  self.assertEqual(args[args.index('--max-length')+1],'512');self.assertEqual(args[args.index('--input-format')+1],'contents')
  helper=context.reference_helper(self.root);context.verify_smoke(self.root,context.load(self.root/context.PLAN_NAME),helper)
  self.assertEqual(context.load(self.root/context.SMOKE_STATUS)['executed_stage_helper_sha256'],seed.sha(self.root/'round3_long_context.py'))
 def test_oom_preserves_evidence_stops_full_training_and_exports_failure(self):
  calls=[]
  def oom(script,*args,**kwargs):
   calls.append((script,args));(context.smoke_folder(self.root)/'console.log').write_text('torch.OutOfMemoryError: CUDA out of memory')
   raise RuntimeError('Training exited with code1')
  self.assertFalse(context.run_smoke(self.root,launcher=oom));self.assertEqual(len(calls),1)
  before=(context.smoke_folder(self.root)/'console.log').read_bytes();launcher=mock.Mock()
  with self.assertRaises((ValueError,FileNotFoundError)):context.train_context(self.root,launcher=launcher)
  launcher.assert_not_called();self.assertEqual(context.load(self.root/context.SMOKE_STATUS)['status'],'FAILED_OOM')
  self.assertFalse(context.run_smoke(self.root,launcher=launcher));launcher.assert_not_called()
  self.assertEqual((context.smoke_folder(self.root)/'console.log').read_bytes(),before)
  archive=context.export_results(self.root)
  with zipfile.ZipFile(archive) as z:
   self.assertEqual(json.loads(z.read('summary.json'))['status'],'smoke_failed_no_full_training')
   self.assertIn('smoke/console.log',z.namelist());self.assertIn('smoke_status.json',z.namelist())
   self.assertFalse(any('safetensors' in n or '.jsonl' in n or 'test_' in n for n in z.namelist()))
 def test_generic_smoke_failure_also_has_no_fallback(self):
  calls=[]
  def fail(*args,**kwargs):calls.append(args);raise RuntimeError('fixture non-memory error')
  self.assertFalse(context.run_smoke(self.root,launcher=fail));self.assertEqual(len(calls),1)
  self.assertEqual(context.load(self.root/context.SMOKE_STATUS)['status'],'FAILED')
  self.assertFalse((self.root/'round3_results'/context.RUN_ID).exists())
 def test_completed_smoke_is_verified_skipped_and_512_shape_tamper_rejected(self):
  self.assertTrue(self.passed_smoke());launcher=mock.Mock()
  self.assertTrue(context.run_smoke(self.root,launcher=launcher));launcher.assert_not_called()
  path=context.smoke_folder(self.root)/context.SMOKE_AUDIT;changed=context.load(path);changed['parts']['dev']['max_encoded_length']=256;fixtures.dump(path,changed)
  with self.assertRaises(ValueError):context.run_smoke(self.root,launcher=launcher)
 def test_passed_smoke_full_run_is_single_child_and_resumable_own_run_only(self):
  self.passed_smoke();calls=[]
  def launch(script,*args,**kwargs):calls.append((script,args));fixtures.completed(self.root,self.spec,best_step=750)
  self.assertEqual(context.train_context(self.root,launcher=launch),'trained');self.assertEqual(len(calls),1)
  self.assertNotIn('--smoke',calls[0][1]);self.assertEqual(calls[0][1][calls[0][1].index('--max-updates')+1],'1000')
  launcher=mock.Mock();self.assertEqual(context.train_context(self.root,launcher=launcher),'already_completed');launcher.assert_not_called()
  folder=self.root/'round3_results'/context.RUN_ID;(folder/'training_summary.json').unlink()
  with self.assertRaisesRegex(ValueError,'Existing full run'):context.train_context(self.root,launcher=launcher)
  checkpoint=folder/'checkpoint-50';checkpoint.mkdir()
  for name in ['optimizer.pt','scheduler.pt','model.safetensors']:(checkpoint/name).write_bytes(b'fixture')
  fixtures.dump(checkpoint/'trainer_state.json',dict(global_step=50))
  self.assertEqual(context.train_context(self.root,resume=True,launcher=launch),'resumed');self.assertIn('--resume',calls[-1][1])
 def test_private_export_adapter_honors_saved_max512_without_mutating_seed_module(self):
  self.passed_smoke();fixtures.completed(self.root,self.spec);seen=[];autocast=[]
  class Model:
   def float(self):return self
   def to(self,device):return self
   def eval(self):return self
   def parameters(self):return [types.SimpleNamespace(dtype='float32')]
  fake_torch=types.SimpleNamespace(float32='float32',bfloat16='bf16',autocast=lambda **kwargs:(autocast.append(kwargs) or contextlib.nullcontext()))
  fake_transformers=types.SimpleNamespace(AutoModelForSequenceClassification=types.SimpleNamespace(from_pretrained=lambda *args,**kwargs:Model()),
   AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *args,**kwargs:object()),DataCollatorWithPadding=lambda *args,**kwargs:object())
  def infer(rows,tokenizer,model,run,*args,**kwargs):
   seen.append((run['max_length'],run['input_format']));return [[2. if i==row['label'] else -1. for i in range(3)] for row in rows]
  exporter=types.SimpleNamespace(__file__=str(self.root/'export_xlmr_scores.py'),infer_logits=infer)
  frozen=types.SimpleNamespace(__file__=str(self.root/'train_transformer.py'))
  with mock.patch.dict(sys.modules,{'torch':fake_torch,'transformers':fake_transformers,'export_xlmr_scores':exporter,'train_transformer':frozen}):
   result=context.export_in_process(self.root)
  self.assertEqual(seen,[(512,'contents')]*4);self.assertEqual([x['enabled'] for x in autocast],[False,True])
  self.assertEqual(seed.PLAN_NAME,'ROUND3_REPLICATION_PLAN.json');self.assertEqual(seed.EXPORT_DIR,'seed_dev_exports')
  self.assertEqual(context.verify_exports(self.root)['status'],'BF16_AGGREGATES_MATCH_LOGS')
  self.assertIn('executed_stage_helper_sha256',result)
 def test_input_shape_check_uses_longest_rows_without_opening_test_files(self):
  self.input.stop()
  class Tokenizer:
   def num_special_tokens_to_add(self,pair=False):return 2
   def __call__(self,texts,**kwargs):return {'input_ids':[[0]*len(text) for text in texts]}
  fake=types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *args,**kwargs:Tokenizer()))
  for part in seed.PARTS:
   path=self.root/'datasets/base'/(part+'.jsonl');path.write_text(''.join(json.dumps(dict(text='a'*length))+'\n' for length in range(500,540)))
  original=pathlib.Path.read_text
  def guard(path,*args,**kwargs):self.assertFalse(path.name.startswith('test_'));return original(path,*args,**kwargs)
  with mock.patch.dict(sys.modules,{'transformers':fake}),mock.patch.object(pathlib.Path,'read_text',guard):
   audit=context.smoke_input_audit(self.root,context.load(self.root/context.PLAN_NAME))
  self.assertEqual(audit['parts']['train']['rows'],32);self.assertEqual(audit['parts']['dev']['rows'],16)
  self.assertEqual(audit['parts']['train']['max_encoded_length'],512)
 def test_notebook_checks_smoke_before_training_and_allows_failure_package(self):
  cells=notebook()['cells'];code='\n'.join(''.join(c['source']) for c in cells if c['cell_type']=='code')
  self.assertLess(code.index('SMOKE_PASSED=run_smoke'),code.index('train_context(ROOT'))
  self.assertEqual(code.count('if SMOKE_PASSED:'),2);self.assertIn('archive=export_results(ROOT)',code)
  for term in ['pip install','run_logged(','historical-test','fp16','sliding_window']:self.assertNotIn(term,code)
  self.assertIn("if name.endswith('.ipynb')",code)


if __name__=='__main__':unittest.main()
