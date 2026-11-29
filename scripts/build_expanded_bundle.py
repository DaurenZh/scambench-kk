"""Create experiment B only after the resumable translation queue completes."""
import argparse
import hashlib
import json
import pathlib
import shutil
import zipfile
from prepare_gpu_bundle import check_sets
from prepare_next_round import NAMES,counts,notebook,fingerprint
from train_transformer import read,write


def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=pathlib.Path,default=pathlib.Path('data/gpu_round2_expanded'))
 args=p.parse_args();src=pathlib.Path('data/gpu_round2_clean');review=pathlib.Path('data/experiments/round2_2026-11-24/expansion_review');translation=review.parent/'expansion_translation'
 audit=json.loads((translation/'translation_audit.json').read_text())
 if audit['complete'] is not True:raise ValueError('Translation is not complete; do not train a moving partial dataset')
 if args.out.exists():raise ValueError('Choose a new versioned output folder')
 candidates=[json.loads(s) for s in (review/'screened_candidates_en.jsonl').read_text().splitlines()]
 silver=[json.loads(s) for s in (translation/'silver_kk.jsonl').read_text().splitlines()]
 source={r['id']:r for r in candidates}
 sets={n:read(src,n) for n in NAMES};held={fingerprint(r['text']) for n in NAMES[2:] for r in sets[n]}
 existing={fingerprint(r['text']) for n in NAMES for r in sets[n]}
 seen=set();accepted=[];rejected=[]
 for r in silver:
  s=source[r['translated_from']]
  if (r['family'],r['label'],r['decision'])!=(s['family'],s['label'],s['decision']):raise ValueError('Silver source mapping differs')
  h=fingerprint(r['text'])
  if h in existing or h in seen:rejected.append(r['id']);continue
  seen.add(h);accepted.append(r)
 # Add paired English/silver only for conversations that passed translation QA.
 used={r['translated_from'] for r in accepted}
 english=[r for r in candidates if r['id'] in used]
 sets['train_en']+=english;sets['train_silver']+=accepted
 check_sets(sets)
 assert not {fingerprint(r['text']) for n in NAMES[:2] for r in sets[n]}&held
 old=json.loads((src/'manifest.json').read_text())
 manifest=dict(old,version='round2-expanded-v1',counts={},sha256={},parent_manifest_sha256=hashlib.sha256((src/'manifest.json').read_bytes()).hexdigest(),
  expansion=dict(added_english=len(english),added_silver=len(accepted),translation_duplicate_exclusions=rejected,
   quality='Similarity/text/target screens plus automatic translation checks. Human semantic/label review pending.'))
 if not accepted:raise ValueError('No translated conversations passed; no expanded run should be launched')
 args.out.mkdir(parents=True)
 for n,rows in sets.items():
  path=args.out/(n+'.jsonl')
  if n in NAMES[2:]:shutil.copy2(src/path.name,path)
  else:path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
  manifest['sha256'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
  manifest['counts'][n]=counts(rows,old['classes'],old['decision_classes'])
  if n in NAMES[2:]:assert manifest['sha256'][path.name]==old['sha256'][path.name]
 write(args.out/'manifest.json',manifest)
 write(args.out/'cleaning_audit.json',dict(parent_cleaning_audit=json.loads((src/'cleaning_audit.json').read_text()),expansion=manifest['expansion']))
 for name in ['train_transformer.py','gpu_launcher.py']:shutil.copy2(pathlib.Path('scripts')/name,args.out/name)
 notebook(args.out)
 path=args.out/'09_round2_training.ipynb'
 content=path.read_text().replace('experiment A: clean data','experiment B: expanded data').replace('risk_mixed_clean_budget8_seed42','risk_mixed_expanded_budget8_seed42').replace('smoke_clean','smoke_expanded').replace('round2_A_results.zip','round2_B_results.zip')
 (args.out/'12_round2_expanded_training.ipynb').write_text(content);path.unlink()
 (args.out/'START_HERE.txt').write_text('Experiment B: paired expansion with automatic checks; human review pending.\nExtract into a NEW folder and use your existing CUDA kernel.\nRun 12_round2_expanded_training.ipynb. Use the same Windows environment as A.\nMaximum 8 epochs, patience 2, epoch selection; effective batch 32.\nReturn round2_B_results.zip. Test scores must not drive checkpoint/settings selection.\n')
 with zipfile.ZipFile(args.out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for path in args.out.iterdir():
   if path.is_file():z.write(path,path.name)
 print('Added English/silver pairs:',len(accepted),'Transfer:',args.out.with_suffix('.zip'))


if __name__=='__main__':main()
