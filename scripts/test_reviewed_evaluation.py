"""Only reviewed locked data may reach inference; outputs preserve primary rules."""
import hashlib
import json
import math
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from evaluate_reviewed_holdout import evaluate
from train_transformer import CLASSES


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def locked_fixture(folder):
    """Unit-test data only; no real human review/result artifact is fabricated."""
    folder.mkdir();digests={}
    for language in ['en','kk']:
        rows=[]
        for label in range(3):
            content=f'UNIT_TEST_PRIVATE_PROMPT_{language}_{label}'
            rows.append({'id':f'fixture-{language}-{label}','family':'fixture-family-'+str(label),'language':language,
                         'label':label,'text':content,
                         'messages':[{'role':'user','content':content,'expected_risk':'metadata must not enter inference'}]})
        path=folder/('test_'+language+'.jsonl');path.write_text(''.join(json.dumps(r)+'\n' for r in rows));digests[path.name]=sha(path)
    manifest={'schema':'round3-reviewed-evaluation-v1','status':'LOCKED_REVIEWED_SYNTHETIC_PILOT','designation':'evaluation_only',
              'classes':CLASSES,'sha256':digests,'review_source_sha256':{'fixture':'unit-test fixture, no real review'},
              'limitations':['Unit-test fixture; not a human-reviewed artifact.']}
    (folder/'manifest.json').write_text(json.dumps(manifest))
    (folder/'LOCK.json').write_text(json.dumps({'manifest_sha256':sha(folder/'manifest.json')}))


class FakeModel:
    instances=[]
    def __init__(self,backend,path,device):
        self.metadata={'backend':'fixture-only','device':device};self.received=[];self.instances.append(self)
    def predict(self,messages):
        self.received.append(messages)
        # Third reference class is deliberately predicted legitimate although its
        # SUMMED attack score .55 exceeds .5. Evaluator must retain argmax.
        if messages[0]['content'].endswith('_1'):values=[.2,.6,.2]
        else:values=[.45,.30,.25]
        raw={c:math.log(v) for c,v in zip(CLASSES,values)}
        return {'risk':max(raw,key=raw.get),'scores':dict(zip(CLASSES,values)),'raw_scores':raw}


class ReviewedEvaluationTests(unittest.TestCase):
    def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name);FakeModel.instances=[]
    def tearDown(self):self.temp.cleanup()
    def test_pending_candidates_rejected_before_model_initialization(self):
        pending=self.root/'pending';pending.mkdir();(pending/'manifest.json').write_text(json.dumps({'status':'PENDING_INDEPENDENT_HUMAN_REVIEW'}))
        with patch('evaluate_reviewed_holdout.LiveRiskModel') as model:
            with self.assertRaisesRegex(ValueError,'Pending candidates'):evaluate(pending,self.root/'out')
            model.assert_not_called()
        self.assertFalse((self.root/'out').exists())
    def test_existing_results_are_preserved_before_any_inference(self):
        out=self.root/'out';out.mkdir();(out/'keep.txt').write_text('original')
        with patch('evaluate_reviewed_holdout.LiveRiskModel') as model:
            with self.assertRaisesRegex(ValueError,'existing evaluation'):evaluate(self.root/'missing',out)
            model.assert_not_called()
        self.assertEqual((out/'keep.txt').read_text(),'original')
    def test_tampered_holdout_is_rejected_before_loading(self):
        holdout=self.root/'locked';locked_fixture(holdout)
        with (holdout/'test_en.jsonl').open('a') as stream:stream.write('\n')
        with patch('evaluate_reviewed_holdout.LiveRiskModel') as model:
            with self.assertRaises(ValueError):evaluate(holdout,self.root/'out')
            model.assert_not_called()
    def test_primary_argmax_metrics_and_prompt_free_outputs(self):
        holdout=self.root/'locked';locked_fixture(holdout);out=self.root/'out'
        with patch('evaluate_reviewed_holdout.LiveRiskModel',FakeModel):result=evaluate(holdout,out,model='fixture-path')
        self.assertEqual(result['audit']['status'],'COMPLETE')
        self.assertEqual(len(FakeModel.instances),1)
        self.assertEqual(len(FakeModel.instances[0].received),6)
        self.assertTrue(all(set(m)=={'role','content'} for messages in FakeModel.instances[0].received for m in messages))
        for name,values in result['partitions'].items():
            self.assertEqual(values['n'],3);self.assertEqual(values['binary']['missed_attacks'],1)
            self.assertEqual(values['binary']['false_alarms'],0)
            predictions=json.loads((out/(name+'_predictions.json')).read_text())
            self.assertEqual(predictions[2]['predicted'],0)
            self.assertEqual(predictions[2]['merged_binary'],'LEGITIMATE')
            self.assertAlmostEqual(predictions[2]['scores']['SUSPICIOUS']+predictions[2]['scores']['SCAM'],.55)
        for path in out.glob('*.json'):
            self.assertNotIn('UNIT_TEST_PRIVATE_PROMPT',path.read_text())
        self.assertIn('None',result['audit']['threshold_selection'])
        self.assertIn('Not fitted or applied',result['audit']['calibration'])
    def test_manifest_language_and_labels_checked_before_model(self):
        holdout=self.root/'locked';locked_fixture(holdout)
        path=holdout/'test_en.jsonl';rows=[json.loads(line) for line in path.read_text().splitlines()];rows[0]['label']='SCAM'
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        manifest=json.loads((holdout/'manifest.json').read_text());manifest['sha256'][path.name]=sha(path)
        (holdout/'manifest.json').write_text(json.dumps(manifest));(holdout/'LOCK.json').write_text(json.dumps({'manifest_sha256':sha(holdout/'manifest.json')}))
        with patch('evaluate_reviewed_holdout.LiveRiskModel') as model:
            with self.assertRaisesRegex(ValueError,'class label'):evaluate(holdout,self.root/'out')
            model.assert_not_called()
    def test_tfidf_cannot_be_reported_as_cuda(self):
        holdout=self.root/'locked';locked_fixture(holdout)
        with patch('evaluate_reviewed_holdout.LiveRiskModel') as model:
            with self.assertRaisesRegex(ValueError,'TF-IDF baseline uses CPU'):evaluate(holdout,self.root/'out',device='cuda')
            model.assert_not_called()


if __name__=='__main__':unittest.main()
