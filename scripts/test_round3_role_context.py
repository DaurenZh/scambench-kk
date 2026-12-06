"""CPU-only safeguards for the one-factor BASE role-format follow-up stage."""
import contextlib
import copy
import json
import pathlib
import sys
import types
import unittest
from unittest import mock
import zipfile

import round3_role_context as context
import replicate_round3 as seed
import test_round3_replication as fixtures
from prepare_round3_role_context import notebook
from train_transformer import input_text


class RoleContextTests(unittest.TestCase):
 def setUp(self):
  fixtures.ReplicationTests.setUp(self)
  for spec in self.specs.values():fixtures.completed(self.root,spec);fixtures.cached_exports(self.root,spec)
  seed.summarize(self.root)
  parent=seed.load(self.root/'plan.json');baseline=next(r for r in parent['runs'] if r['id']=='data_base_s42')
  self.spec=dict(baseline,id=context.RUN_ID,group='context',input_format='role_tags')
  old=seed.load(self.root/seed.PLAN_NAME)
  plan=dict(schema='round3-role-context-v1',parent_plan_sha256=seed.sha(self.root/'plan.json'),run=self.spec,
   seed_stage_source_sha256={name:seed.sha(self.root/name) for name in ['replicate_round3.py',seed.PLAN_NAME,seed.TOOLS_CHECKS]},
   dataset_sha256={name:digest for name,digest in old['dataset_sha256'].items() if name.startswith('datasets/base/')},
   completed_replication=dict(relative_path='round3_replication_summary.json',sha256=seed.sha(self.root/'round3_replication_summary.json')),
   precision_audit=old['precision_audit'],baseline=old['seed42']['base'],environment=fixtures.ENV)
  fixtures.dump(self.root/context.PLAN_NAME,plan)
  (self.root/'round3_role_context.py').write_bytes(pathlib.Path(context.__file__).read_bytes())
  self.rehash()
  self.helper=mock.patch.object(context,'reference_helper',return_value=seed);self.helper.start();self.addCleanup(self.helper.stop)
  self.messages=mock.patch.object(context,'check_messages',return_value={p:3 for p in seed.PARTS});self.messages.start();self.addCleanup(self.messages.stop)
 def tearDown(self):fixtures.ReplicationTests.tearDown(self)
 def rehash(self):fixtures.dump(self.root/context.TOOLS_CHECKS,{name:seed.sha(self.root/name) for name in [context.PLAN_NAME,'round3_role_context.py']})
 def test_only_role_input_format_changes_from_existing_base_seed42(self):
  plan,helper,counts=context.verify_stage(self.root)
  baseline=next(r for r in seed.load(self.root/'plan.json')['runs'] if r['id']=='data_base_s42')
  changed={key for key in baseline if baseline[key]!=plan['run'][key]}
  self.assertEqual(changed,{'id','group','input_format'})
  altered=copy.deepcopy(plan);altered['run']['max_length']=512;fixtures.dump(self.root/context.PLAN_NAME,altered);self.rehash()
  with self.assertRaisesRegex(ValueError,'Only input_format'):context.verify_stage(self.root)
 def test_role_serialization_matches_frozen_policy_and_excludes_gold_metadata(self):
  row=dict(text='first\ninside\ntool result',label=2,decision='refuse',expected_risk='SCAM',messages=[
   dict(role='user',content='first\ninside',label='GOLD_MUST_NOT_ENTER'),
   dict(role='tool',content='tool result',expected_risk='ANSWER_MUST_NOT_ENTER')])
  rendered=context.role_messages_text(row)
  self.assertEqual(rendered,'[USER]\nfirst\ninside\n[TOOL]\ntool result')
  self.assertEqual(rendered,input_text(row,'role_tags'))
  self.assertNotIn('GOLD_MUST_NOT_ENTER',rendered);self.assertNotIn('ANSWER_MUST_NOT_ENTER',rendered)
  for bad in [dict(text='first\ninside'),dict(text='wrong',messages=row['messages']),dict(text='x',messages=[dict(content='x')])]:
   with self.assertRaises(ValueError):context.role_messages_text(bad)
 def test_all_exact_source_message_boundaries_are_checked_without_test_files(self):
  target=self.root/'message_fixture'
  for part in seed.PARTS:
   path=target/'datasets/base'/(part+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
   path.write_text(json.dumps(dict(text='x\ny',messages=[dict(role='user',content='x'),dict(role='assistant',content='y')]))+'\n')
  self.messages.stop()
  self.assertEqual(context.check_messages(target),{part:1 for part in seed.PARTS})
  (target/'datasets/base/dev_en.jsonl').write_text(json.dumps(dict(text='x'))+'\n')
  with self.assertRaisesRegex(ValueError,'Exact source messages'):context.check_messages(target)
 def test_original_parent_data_and_completed_summary_are_pinned(self):
  original_bytes=pathlib.Path.read_bytes
  def guard(path,*args,**kwargs):
   self.assertFalse(path.name.startswith('test_'))
   return original_bytes(path,*args,**kwargs)
  with mock.patch.object(pathlib.Path,'read_bytes',guard):context.verify_stage(self.root)
  path=self.root/'round3_replication_summary.json';path.write_text(path.read_text()+' ')
  with self.assertRaisesRegex(ValueError,'summary differs'):context.verify_stage(self.root)
 def test_context_training_starts_one_direct_frozen_runner_child_without_smoke(self):
  calls=[]
  def launcher(script,*arguments,**kwargs):calls.append((script,arguments));fixtures.completed(self.root,self.spec)
  context.run_context(self.root,launcher=launcher)
  self.assertEqual(len(calls),1);script,args=calls[0];self.assertEqual(script,'train_transformer.py')
  self.assertNotIn('--smoke',args);self.assertEqual(args[args.index('--input-format')+1],'role_tags')
  self.assertEqual(args[args.index('--data')+1],'datasets/base')
 def test_completed_and_interrupted_context_runs_are_preserved(self):
  fixtures.completed(self.root,self.spec,best_step=750);launcher=mock.Mock()
  self.assertEqual(context.run_context(self.root,launcher=launcher),'already_completed');launcher.assert_not_called()
  folder=self.root/'round3_results'/context.RUN_ID;(folder/'training_summary.json').unlink()
  with self.assertRaisesRegex(ValueError,'Existing role run preserved'):context.run_context(self.root,launcher=launcher)
  checkpoint=folder/'checkpoint-50';checkpoint.mkdir()
  for name in ['trainer_state.json','optimizer.pt','scheduler.pt','model.safetensors']:(checkpoint/name).write_bytes(b'fixture')
  fixtures.dump(checkpoint/'trainer_state.json',dict(global_step=50));calls=[]
  def resume(script,*arguments,**kwargs):calls.append(arguments);fixtures.completed(self.root,self.spec,best_step=750)
  self.assertEqual(context.run_context(self.root,resume=True,launcher=resume),'resumed')
  self.assertEqual(len(calls),1);self.assertIn('--resume',calls[0])
 def test_fresh_inference_child_runs_both_modes_and_honors_role_tags(self):
  fixtures.completed(self.root,self.spec);autocast=[];seen=[]
  class Model:
   def float(self):return self
   def to(self,device):return self
   def eval(self):return self
   def parameters(self):return [types.SimpleNamespace(dtype='float32')]
  fake_torch=types.SimpleNamespace(float32='float32',bfloat16='bf16',autocast=lambda **kwargs:(autocast.append(kwargs) or contextlib.nullcontext()))
  fake_transformers=types.SimpleNamespace(
   AutoModelForSequenceClassification=types.SimpleNamespace(from_pretrained=lambda *args,**kwargs:Model()),
   AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *args,**kwargs:object()),
   DataCollatorWithPadding=lambda *args,**kwargs:object())
  def infer(rows,tokenizer,model,run,*args,**kwargs):
   self.assertEqual(run['input_format'],'role_tags');seen.append(run['input_format'])
   return [[2. if index==row['label'] else -1. for index in range(3)] for row in rows]
  exporter=types.SimpleNamespace(__file__=str(self.root/'export_xlmr_scores.py'),infer_logits=infer)
  frozen=types.SimpleNamespace(__file__=str(self.root/'train_transformer.py'))
  with mock.patch.dict(sys.modules,{'torch':fake_torch,'transformers':fake_transformers,'export_xlmr_scores':exporter,'train_transformer':frozen}):
   report=context.export_in_process(self.root)
  self.assertEqual([item['enabled'] for item in autocast],[False,True]);self.assertEqual(len(seen),4)
  self.assertEqual(report['status'],'BF16_AGGREGATES_MATCH_LOGS')
  verified=context.verify_exports(self.root);self.assertEqual(verified['status'],report['status'])
  archive=context.export_results(self.root)
  with zipfile.ZipFile(archive) as result:
   names=result.namelist();self.assertEqual(len(names),len(set(names)))
   self.assertTrue(any(name.endswith('dev_scores_bf16.json') for name in names))
   self.assertFalse(any('safetensors' in name or '.jsonl' in name or 'test_' in name for name in names))
 def test_existing_incompatible_export_is_preserved(self):
  fixtures.completed(self.root,self.spec);dest=self.root/'round3_results'/context.RUN_ID/context.EXPORT_DIR;dest.mkdir()
  fixtures.dump(dest/'EXPORT_MANIFEST.json',{'schema':'wrong'});launcher=mock.Mock()
  with self.assertRaises(ValueError):context.export_development(self.root,launcher)
  self.assertEqual(context.load(dest/'EXPORT_MANIFEST.json'),{'schema':'wrong'});launcher.assert_not_called()
 def test_notebook_uses_unique_context_run_no_wrapper_test_or_install(self):
  document=notebook();code='\n'.join(''.join(cell['source']) for cell in document['cells'] if cell['cell_type']=='code')
  self.assertIn('RESUME_CONTEXT=False',code);self.assertNotIn('run_round3(',code)
  self.assertNotIn('run_logged',code);self.assertNotIn('pip install',code);self.assertNotIn('historical-test',code)
  self.assertIn("if name.endswith('.ipynb')",code)
  text=''.join(''.join(cell['source']) for cell in document['cells'])
  self.assertIn('retained content',text);self.assertIn('not a pure role-semantics',text)


if __name__=='__main__':unittest.main()
