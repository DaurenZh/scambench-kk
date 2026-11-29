"""Summarize clean baselines and historical XLM-R errors by original token length."""
import argparse
import json
import pathlib
from train_transformer import read,score,write
from import_gpu_results import align_predictions


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--tokenizer',default='data/local_models/xlmr_original_3epoch/gpu_results_4gb/risk_mixed_3epoch_seed42')
 args=p.parse_args()
 from transformers import AutoTokenizer
 token=AutoTokenizer.from_pretrained(args.tokenizer,local_files_only=True)
 root=pathlib.Path('data/experiments/round2_2026-11-24');root.mkdir(exist_ok=True)
 historical=pathlib.Path('data/experiments/deadline_2026-11-23/xlmr_mixed_risk')
 run=json.loads((historical/'run.json').read_text());budget=run['max_length']-token.num_special_tokens_to_add(pair=False)
 report=dict(scope='Historical XLM-R trained on previous data, not a round-2 transformer result. Test rows are unchanged.',
             token_budget_without_special_tokens=budget,models={})
 for lang in ['test_en','test_kk']:
  rows=read('data/gpu_round2_clean',lang)
  lengths=[len(ids) for ids in token([r['text'] for r in rows],add_special_tokens=False,truncation=False,verbose=False)['input_ids']]
  for name,path in [('historical_xlmr',historical/f'{lang}_predictions.json'),('clean_word_tfidf',root/'risk_tfidf'/f'word_mixed_{lang}_predictions.json')]:
   predictions=align_predictions(json.loads(path.read_text()),rows)
   buckets={}
   for label,predicate in [('within_256_input',lambda n:n<=budget),('truncated_256_input',lambda n:n>budget)]:
    chosen=[r for r,n in zip(predictions,lengths) if predicate(n)]
    buckets[label]=dict(rows=len(chosen),metrics=score([r['label'] for r in chosen],[r['predicted'] for r in chosen]))
   report['models'][lang+'/'+name]=buckets
 write(root/'length_diagnostics.json',report)
 for name,buckets in report['models'].items():
  print(name,{b:(r['rows'],round(r['metrics']['macro_f1'],4)) for b,r in buckets.items()})


if __name__=='__main__':main()
