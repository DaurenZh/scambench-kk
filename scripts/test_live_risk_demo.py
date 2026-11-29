"""Guard live input isolation, score interpretation and measurement scope."""
import hashlib
import json
import pathlib
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from live_risk_demo import LiveRiskModel,normalized_scores
from train_transformer import CLASSES


class LiveDemoTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.path=pathlib.Path(self.temp.name)/'model.joblib'
  texts=['normal meeting notes','ordinary public agenda','uncertain verification request','please verify invoice','send secret password','steal confidential token']
  v=TfidfVectorizer(ngram_range=(1,2));m=LinearSVC(random_state=0).fit(v.fit_transform(texts),[0,0,1,1,2,2])
  joblib.dump(dict(model=m,vectorizer=v,classes=CLASSES,manifest_sha256='fixture-only'),self.path)
  self.model=LiveRiskModel('tfidf',self.path)
 def tearDown(self):self.temp.cleanup()
 def test_reference_metadata_is_not_input(self):
  first=self.model.predict([dict(role='user',content='normal meeting notes')])
  second=self.model.predict([dict(role='system',content='normal meeting notes',expected_risk='SCAM')])
  self.assertEqual(first['raw_scores'],second['raw_scores'])
  self.assertEqual(first['input_sha256'],hashlib.sha256(b'normal meeting notes').hexdigest())
  self.assertEqual(first['risk'],'LEGITIMATE')
 def test_scores_and_measurements_have_explicit_scope(self):
  result=self.model.predict([dict(content='send secret password')])
  self.assertAlmostEqual(sum(result['scores'].values()),1)
  self.assertIn('NOT calibrated',result['score_interpretation'])
  self.assertGreater(result['timing_ms']['total'],0)
  report=self.model.benchmark(warmup=0,repeats=2)
  self.assertEqual(report['model']['backend'],'expanded_word_tfidf')
  self.assertEqual(report['model']['device'],'cpu')
  self.assertTrue(all(r['inference_peak_allocated_bytes'] is None for r in report['measurements']))
  self.assertTrue(all(r['median_ms']>0 for r in report['measurements']))
 def test_invalid_inputs_and_scores_are_rejected(self):
  for messages in [[],[dict(content=None)]]:
   with self.assertRaises(ValueError):self.model.predict(messages)
  with self.assertRaises(ValueError):normalized_scores([float('nan'),0,1])
  with self.assertRaises(ValueError):normalized_scores([0,1])


if __name__=='__main__':unittest.main()
