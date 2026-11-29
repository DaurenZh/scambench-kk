"""Reject mismatched models, changed inputs, implausible memory and bad quantiles."""
import copy
import hashlib
import unittest
from import_live_measurements import validate_measurements
from live_risk_demo import BENCHMARK_INPUTS
from train_transformer import CLASSES


def fixture():
 expected=dict(model_weights_sha256='a'*64,manifest_sha256='b'*64,best_model_checkpoint='model/checkpoint-2508',model_parameters=278045955,max_length=256)
 model=dict(expected,backend='xlmr',device='cuda',classes=CLASSES,gpu='fixture GPU',gpu_total_bytes=4*2**30,model_dtype='torch.float32')
 rows=[]
 for name,text in BENCHMARK_INPUTS:
  rows.append(dict(case=name,input_sha256=hashlib.sha256(text.encode()).hexdigest(),repeats=10,warmup=2,
    median_ms=10.,p95_ms=10.,serial_pipeline_requests_per_second=100.,
    input_processing=dict(used_tokens=8,retained_tokens=5,original_content_tokens=3,padding_tokens=3,
      max_length=256,truncated=False,token_ids=[0,5,5,5,2,1,1,1],attention_mask=[1]*5+[0]*3),
    inference_peak_allocated_bytes=1120000000,inference_peak_reserved_bytes=1200000000))
 return dict(model=model,protocol='Batch 1; warmup excluded; synchronized CUDA; excludes load',peak_memory_scope='Inference only',measurements=rows),expected


class MeasurementTests(unittest.TestCase):
 def test_summary_only_is_accepted_without_claiming_quantile_recomputation(self):
  payload,expected=fixture();rows,raw=validate_measurements(payload,expected)
  self.assertFalse(raw);self.assertEqual(len(rows),3)
  self.assertAlmostEqual(rows[0]['allocated_MiB'],1120000000/2**20)
 def test_rejects_wrong_model_or_input(self):
  payload,expected=fixture();payload['model']['model_weights_sha256']='c'*64
  with self.assertRaisesRegex(ValueError,'identity'):validate_measurements(payload,expected)
  payload,expected=fixture();payload['measurements'][0]['input_sha256']='c'*64
  with self.assertRaisesRegex(ValueError,'input'):validate_measurements(payload,expected)
 def test_rejects_invalid_mask_and_memory(self):
  payload,expected=fixture();payload['measurements'][0]['input_processing']['attention_mask']=[1]*8
  with self.assertRaisesRegex(ValueError,'mask'):validate_measurements(payload,expected)
  payload,expected=fixture();payload['measurements'][0]['inference_peak_allocated_bytes']=1000
  with self.assertRaisesRegex(ValueError,'parameter storage'):validate_measurements(payload,expected)
 def test_recomputes_raw_samples_when_available(self):
  payload,expected=fixture()
  for r in payload['measurements']:r['timing_samples_ms']=[10.]*10
  _,raw=validate_measurements(payload,expected);self.assertTrue(raw)
  payload['measurements'][0]['median_ms']=9.
  with self.assertRaisesRegex(ValueError,'arithmetic'):validate_measurements(payload,expected)


if __name__=='__main__':unittest.main()
