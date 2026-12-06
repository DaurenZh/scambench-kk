"""CPU-only guards for additive precision audit, source isolation and comparison."""
import contextlib
import copy
import hashlib
import importlib
import json
import pathlib
import tempfile
import types
import unittest
from unittest.mock import patch

import audit_round3_precision as audit
from prepare_round3_precision import notebook,prepare


def metrics():
 result={}
 for prefix in ['','en_','kk_']:
  result.update({prefix+'macro_f1':.8,prefix+'binary_macro_f1':.9,prefix+'accuracy':.8,
                 prefix+'attack_misses':1,prefix+'legitimate_false_alarms':0,prefix+'scam_recall':.6})
 return result


def source_fixture(root):
 """No train/test file exists; selective source validation must still succeed."""
 scripts={'train_transformer.py':'# frozen stub\n','export_xlmr_scores.py':'# frozen exporter stub\n','run_round3.py':'# frozen launcher stub\n','gpu_launcher.py':'# frozen child stub\n'}
 checks={};source_hashes={}
 for name,text in scripts.items():
  path=root/name;path.write_text(text);checks[name]=audit.sha(path);source_hashes[name]=checks[name]
 (root/'plan.json').write_text(json.dumps({'runs':[]}));checks['plan.json']=audit.sha(root/'plan.json')
 rows={'dev_en':[{'id':'en-1','family':'family-1','label':0,'language':'en','text':'fixture en'}],
       'dev_silver':[{'id':'kk-1','family':'family-2','label':1,'language':'kk','text':'fixture kk'}]}
 for dataset in audit.RUNS.values():
  folder=root/'datasets'/dataset;folder.mkdir(parents=True);manifest={'classes':audit.CLASSES,'sha256':{}}
  for name,values in rows.items():
   path=folder/(name+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in values));digest=audit.sha(path)
   checks[str(path.relative_to(root))]=digest;manifest['sha256'][path.name]=digest
  path=folder/'manifest.json';path.write_text(json.dumps(manifest));checks[str(path.relative_to(root))]=audit.sha(path)
 (root/'checksums.json').write_text(json.dumps(checks))
 return {'FROZEN_PLAN_SHA':audit.sha(root/'plan.json'),'FROZEN_CHECKSUMS_SHA':audit.sha(root/'checksums.json'),
         'FROZEN_SOURCES':source_hashes,'DEV_COUNTS':{'dev_en':1,'dev_silver':1}}


class PrecisionTests(unittest.TestCase):
 def test_metric_matches_and_count_mismatches_are_retained(self):
  values=metrics();logged={'eval_'+k:v for k,v in values.items()}
  result=audit.compare_metrics(values,logged,{'dev_en':10,'dev_silver':5})
  self.assertTrue(result['all_metrics_match_logged']);self.assertTrue(result['all_aggregate_error_counts_match_logged'])
  changed=dict(values,accuracy=.6,attack_misses=2)
  result=audit.compare_metrics(changed,logged,{'dev_en':10,'dev_silver':5})
  self.assertFalse(result['all_metrics_match_logged']);self.assertFalse(result['all_aggregate_error_counts_match_logged'])
  self.assertEqual(result['scopes']['pooled']['three_class_errors']['computed'],6)
  self.assertEqual(result['scopes']['pooled']['binary_errors']['computed'],2)
 def test_precision_context_requests_bf16_without_converting_weights(self):
  calls=[]
  class Torch:
   bfloat16='BF16_SENTINEL'
   def autocast(self,**kwargs):calls.append(kwargs);return contextlib.nullcontext()
  with audit.bf16_context(Torch()):pass
  self.assertEqual(calls,[{'device_type':'cuda','dtype':'BF16_SENTINEL','enabled':True}])
 def test_source_guard_reads_only_dev_not_train_or_test(self):
  with tempfile.TemporaryDirectory() as temp:
   root=pathlib.Path(temp);constants=source_fixture(root)
   original=pathlib.Path.open;opened=[]
   def restricted(path,*args,**kwargs):
    opened.append(path.name)
    if path.name.startswith(('test_','train_')) and path.suffix=='.jsonl':raise AssertionError('Train/test content must not be read')
    return original(path,*args,**kwargs)
   with patch.multiple(audit,**constants),patch.object(pathlib.Path,'open',restricted):
    _,datasets,fingerprints=audit.verify_sources(root)
   self.assertEqual(set(datasets),set(audit.RUNS.values()))
   self.assertFalse(any(name.startswith(('test_','train_')) and name.endswith('.jsonl') for name in opened))
   (root/'train_transformer.py').write_text('# altered source\n')
   with patch.multiple(audit,**constants):
    with self.assertRaisesRegex(ValueError,'Frozen source differs'):audit.verify_sources(root)
 def test_native_bf16_is_not_inferred_from_default_emulation_query(self):
  calls=[]
  class Cuda:
   def is_available(self):return True
   def get_device_name(self,index):return 'fixture GPU'
   def get_device_capability(self,index):return (7,5)
   def is_bf16_supported(self,**kwargs):calls.append(kwargs);return not kwargs
  torch=types.SimpleNamespace(__version__='fixture',version=types.SimpleNamespace(cuda='fixture'),cuda=Cuda(),
     backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),cudnn=types.SimpleNamespace(allow_tf32=False)))
  with patch.object(audit.importlib.metadata,'version',return_value='fixture'):
   env=audit.cuda_environment(torch)
  self.assertTrue(env['default_bf16_query']);self.assertFalse(env['native_bf16'])
  self.assertIn({'including_emulation':False},calls)
  def legacy_query(**kwargs):
   if kwargs:raise TypeError('old API')
   return True
  torch.cuda.is_bf16_supported=legacy_query
  with patch.object(audit.importlib.metadata,'version',return_value='fixture'):
   self.assertIsNone(audit.cuda_environment(torch)['native_bf16'])
 def test_score_identity_cannot_be_reused_for_another_model(self):
  rows={name:[{'id':name,'family':'family-'+name,'label':0}] for name in audit.DEV_NAMES}
  run={'manifest_sha256':'dataset'};summary={'best_model_checkpoint':'selected'}
  scores={'manifest_sha256':'dataset','classes':audit.CLASSES,'model_weights_sha256':'weights','best_model_checkpoint':'selected',
   'partition_selection':'dev_only','partitions':{name:[dict(row,logits=[1.,0.,-1.]) for row in values] for name,values in rows.items()}}
  self.assertEqual(set(audit.align_scores(scores,rows,run,summary,'weights')),set(audit.DEV_NAMES))
  with self.assertRaisesRegex(ValueError,'identity differs'):audit.align_scores(scores,rows,run,summary,'different-weights')
  bad=copy.deepcopy(scores);bad['partitions']['test_en']=[]
  with self.assertRaisesRegex(ValueError,'development-only'):audit.align_scores(bad,rows,run,summary,'weights')
 def test_changed_label_counts_do_not_assume_logged_item_identity(self):
  rows={name:[{'label':0},{'label':2}] for name in audit.DEV_NAMES}
  first={name:[[1,0,0],[0,0,1]] for name in audit.DEV_NAMES}
  second={name:[[0,1,0],[1,0,0]] for name in audit.DEV_NAMES}
  result=audit.compare_predictions(first,second,rows)
  self.assertEqual(result['dev_en']['changed_three_class_predictions'],2)
  self.assertEqual(result['dev_en']['changed_binary_predictions'],2)
  self.assertEqual(result['dev_en']['bf16_regressions_vs_fp32'],2)
 def test_existing_audit_cannot_be_overwritten_before_source_or_model_access(self):
  with tempfile.TemporaryDirectory() as temp:
   root=pathlib.Path(temp);out=root/'audit';out.mkdir()
   with patch.object(audit,'verify_sources') as verify:
    with self.assertRaisesRegex(ValueError,'fresh --out'):audit.audit(root,root,out)
    verify.assert_not_called()
 def test_notebook_adds_files_and_uses_one_logged_child_with_out(self):
  doc=notebook();codes=[''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code']
  joined='\n'.join(codes)
  self.assertEqual(joined.count("run_logged('audit_round3_precision.py'"),1)
  self.assertIn("'--out'",joined);self.assertNotIn("'--output'",joined)
  self.assertNotIn('pip install',joined);self.assertNotIn("['train'",joined)
  for code in codes:compile(code,'precision-notebook','exec')
  with tempfile.TemporaryDirectory() as temp:
   out=pathlib.Path(temp)/'tools';archive=prepare(out)
   import zipfile
   with zipfile.ZipFile(archive) as z:
    names=set(z.namelist());self.assertEqual(len(names),4)
    self.assertNotIn('checksums.json',names);self.assertNotIn('START_HERE.txt',names)
   with self.assertRaisesRegex(ValueError,'fresh tools'):prepare(out)
 def test_executed_notebook_changes_do_not_block_retry_but_script_changes_do(self):
  with tempfile.TemporaryDirectory() as temp:
   out=pathlib.Path(temp)/'tools';prepare(out)
   (out/'plan.json').write_text('{"fixture":"unit test, not a training plan"}')
   doc=json.loads((out/'17_round3_precision_audit.ipynb').read_text())
   doc['cells'][1]['execution_count']=1
   doc['cells'][1]['outputs']=[{'output_type':'stream','name':'stdout','text':['saved execution output']}]
   (out/'17_round3_precision_audit.ipynb').write_text(json.dumps(doc))
   code=next(''.join(c['source']) for c in doc['cells'] if c['cell_type']=='code')
   # The fixture plan is the only substituted trust root; the runtime guard is
   # executed exactly as distributed, including all package script checks.
   code=code.replace(audit.FROZEN_PLAN_SHA,audit.sha(out/'plan.json'))
   with patch.object(pathlib.Path,'cwd',return_value=out),patch('builtins.print'):
    exec(compile(code,'precision-notebook','exec'),{})
   with (out/'audit_round3_precision.py').open('a') as stream:stream.write('\n# unexpected modification\n')
   with patch.object(pathlib.Path,'cwd',return_value=out),patch('builtins.print'):
    with self.assertRaisesRegex(AssertionError,'audit_round3_precision.py'):
     exec(compile(code,'precision-notebook','exec'),{})
 def test_cli_accepts_out_not_output(self):
  with patch.object(audit,'audit',return_value={}) as run:
   audit.main(['--bundle','bundle','--runs-root','saved-models','--out','new-audit'])
   self.assertEqual(run.call_args.args[2],pathlib.Path('new-audit'))


if __name__=='__main__':unittest.main()
