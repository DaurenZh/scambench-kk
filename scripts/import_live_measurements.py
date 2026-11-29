"""Check a reported Windows B inference benchmark; preserve scope and provenance."""
import argparse
import csv
import hashlib
import json
import math
import pathlib

import numpy as np
from live_risk_demo import BENCHMARK_INPUTS
from train_transformer import CLASSES,write

ROOT=pathlib.Path(__file__).resolve().parents[1]
RUNS=ROOT/'data/experiments/round2_2026-11-24'


def validate_measurements(payload,expected):
 model=payload['model']
 if model.get('backend')!='xlmr' or model.get('device')!='cuda' or model.get('classes')!=CLASSES:
  raise ValueError('Expected a three-class XLM-R CUDA benchmark')
 for key in ['model_weights_sha256','manifest_sha256','model_parameters','max_length']:
  if model.get(key)!=expected[key]:raise ValueError('Wrong model identity: '+key)
 if model['best_model_checkpoint'].replace('\\','/')!=expected['best_model_checkpoint'].replace('\\','/'):
  raise ValueError('Wrong selected checkpoint')
 if not model.get('gpu') or not isinstance(model.get('gpu_total_bytes'),int) or model['gpu_total_bytes']<=0:
  raise ValueError('Missing GPU identity/capacity')
 protocol=payload.get('protocol','')
 if not all(term in protocol for term in ['Batch 1','warmup excluded','synchronized CUDA','excludes load']):
  raise ValueError('Missing declared timing scope')
 if 'Inference only' not in payload.get('peak_memory_scope',''):raise ValueError('Memory scope is not inference')
 expected_inputs={name:hashlib.sha256(text.encode()).hexdigest() for name,text in BENCHMARK_INPUTS}
 rows=payload['measurements']
 if len(rows)!=3 or {r['case'] for r in rows}!=set(expected_inputs):raise ValueError('Wrong/missing benchmark cases')
 verified=[];raw_samples=True
 bytes_per_parameter={'torch.float32':4,'torch.float16':2,'torch.bfloat16':2,'torch.float64':8}.get(model.get('model_dtype'))
 if bytes_per_parameter is None:raise ValueError('Unknown inference parameter dtype')
 for row in rows:
  if row['input_sha256']!=expected_inputs[row['case']]:raise ValueError('Benchmark input differs')
  if type(row['repeats']) is not int or row['repeats']<2 or type(row['warmup']) is not int or row['warmup']<1:
   raise ValueError('Invalid repeat/warmup counts')
  for key in ['median_ms','p95_ms','serial_pipeline_requests_per_second']:
   if not isinstance(row[key],(int,float)) or not math.isfinite(row[key]) or row[key]<=0:raise ValueError('Invalid timing summary')
  if row['p95_ms']<row['median_ms']:raise ValueError('p95 is below median')
  p=row['input_processing'];length=p['used_tokens'];retained=p['retained_tokens'];original=p['original_content_tokens']
  if not all(type(n) is int and n>=0 for n in [length,retained,original,p['padding_tokens']]):raise ValueError('Invalid lengths')
  if length>256 or length%8 or retained!=min(original+2,256) or length-retained!=p['padding_tokens']:
   raise ValueError('Unexpected truncation/padding lengths')
  if bool(p['truncated'])!=(original+2>256) or p['max_length']!=256:raise ValueError('Truncation flag differs')
  ids=p['token_ids'];mask=p['attention_mask']
  if len(ids)!=length or mask!=[1]*retained+[0]*(length-retained):raise ValueError('Invalid IDs/mask shape')
  if any(type(i) is not int or not 0<=i<250002 for i in ids):raise ValueError('Invalid token ID')
  if ids[0]!=0 or ids[retained-1]!=2 or any(i!=1 for i in ids[retained:]):raise ValueError('Unexpected special/pad IDs')
  allocated=row['inference_peak_allocated_bytes'];reserved=row['inference_peak_reserved_bytes']
  if not all(type(n) is int and n>0 for n in [allocated,reserved]) or allocated>reserved or reserved>model['gpu_total_bytes']:
   raise ValueError('Invalid allocated/reserved memory values')
  if allocated<model['model_parameters']*bytes_per_parameter:raise ValueError('Allocation is below loaded parameter storage')
  samples=row.get('timing_samples_ms')
  if samples is None:raw_samples=False
  else:
   x=np.asarray(samples,dtype=float)
   if x.shape!=(row['repeats'],) or not np.isfinite(x).all() or (x<=0).any():raise ValueError('Invalid timing samples')
   for actual,reported in [(float(np.median(x)),row['median_ms']),(float(np.percentile(x,95)),row['p95_ms']),
                           (float(1000*len(x)/x.sum()),row['serial_pipeline_requests_per_second'])]:
    if not math.isclose(actual,reported,rel_tol=1e-6,abs_tol=1e-6):raise ValueError('Timing arithmetic differs')
  verified.append(dict(case=row['case'],used_tokens=length,median_ms=row['median_ms'],p95_ms=row['p95_ms'],
       allocated_MiB=allocated/2**20,reserved_MiB=reserved/2**20,
       repeats=row['repeats'],warmup=row['warmup'],serial_requests_per_second=row['serial_pipeline_requests_per_second']))
 return verified,raw_samples


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('source',type=pathlib.Path)
 p.add_argument('--output',type=pathlib.Path,default=RUNS/'live_demo')
 args=p.parse_args();payload=json.loads(args.source.read_text(encoding='utf-8-sig'))
 run=json.loads((RUNS/'xlmr_B_verified/run.json').read_text())
 summary=json.loads((RUNS/'xlmr_B_verified/training_summary.json').read_text())
 diag=json.loads((RUNS/'model_B_diagnostics/verification.json').read_text())
 expected=dict(model_weights_sha256=diag['model_weights_sha256'],manifest_sha256=run['manifest_sha256'],
      best_model_checkpoint=summary['best_model_checkpoint'],model_parameters=278045955,max_length=256)
 verified,raw_samples=validate_measurements(payload,expected)
 args.output.mkdir(exist_ok=True,parents=True)
 source_digest=hashlib.sha256(args.source.read_bytes()).hexdigest()
 canonical=args.output/'efficiency_B_windows.json'
 if canonical.exists() and json.loads(canonical.read_text())!=payload:raise ValueError('Canonical measurements differ; choose a new output folder')
 write(canonical,payload)
 report=dict(status='validated B identity, declared protocol, input fingerprints and summary consistency',
       source_sha256=source_digest,canonical_sha256=hashlib.sha256(canonical.read_bytes()).hexdigest(),
       source_file=str(args.source),raw_timing_samples_present=raw_samples,
       timing_arithmetic='recomputed from raw samples' if raw_samples else 'median/p95/throughput supplied as summaries; raw-sample arithmetic cannot be recomputed',
       local_GPU_rerun=False,model_weights_sha256=expected['model_weights_sha256'],manifest_sha256=expected['manifest_sha256'],
       measurements=verified,
       limits=['Reported Windows measurements, not an independent local CUDA rerun.',
               'Ten samples per case; warmed serial batch-1 pipeline timing, not server-load or maximum-batch throughput.',
               'Allocated/reserved are PyTorch inference allocator peaks including the loaded model, not full-process GPU use.',
               'Training peak GPU memory remains unmeasured.',
               'Benchmark execution does not by itself establish that an unseen instructor example was demonstrated.'])
 write(args.output/'B_measurement_verification.json',report)
 provenance_path=RUNS/'defense_evidence/training_efficiency_provenance.json'
 if provenance_path.exists():
  provenance=json.loads(provenance_path.read_text())
  provenance.update(xlmr_B_gpu_inference_latency='Reported Windows benchmark received; B identity/input/scope summaries validated. No local CUDA rerun.',
       xlmr_B_inference_memory='Reported allocated/reserved PyTorch inference peaks; includes the loaded model.',
       GPU_measurement_source_sha256=source_digest)
  write(provenance_path,provenance)
 with (args.output/'B_inference_efficiency.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(verified[0]));w.writeheader();w.writerows(verified)
 print(json.dumps(report,indent=2))


if __name__=='__main__':main()
