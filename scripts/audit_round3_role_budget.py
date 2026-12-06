"""Measure development token budgets locally; no model inference or label review."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import numpy as np
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    from train_transformer import input_text

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'data/round3_gpu_bundle')
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError('Use a new output destination')
    checksums = json.loads((args.bundle / 'checksums.json').read_text())
    files = ['datasets/base/dev_en.jsonl', 'datasets/base/dev_silver.jsonl']
    rows, parts = [], []
    for name in files:
        path = args.bundle / name
        if sha(path) != checksums[name]:
            raise ValueError('Frozen development data fingerprint mismatch')
        block = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        rows.extend(block)
        parts.extend(['en' if name.endswith('dev_en.jsonl') else 'silver_kk'] * len(block))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    special = tokenizer.num_special_tokens_to_add(pair=False)
    budget = args.max_length - special
    if budget < 2:
        raise ValueError('Maximum length must allow at least two text tokens')
    lengths = {}
    for mode in ['contents', 'role_tags']:
        encoded = tokenizer([input_text(row, mode) for row in rows],
                            add_special_tokens=False, truncation=False, padding=False)
        lengths[mode] = np.array([len(tokens) for tokens in encoded['input_ids']])
    result = {
        'schema': 'round3-development-role-budget-v1',
        'scope': 'Local tokenizer-only development diagnostic; no training, inference, accuracy, or test evaluation.',
        'source_sha256': {name: checksums[name] for name in files},
        'tokenizer_sha256': {p.name: sha(p) for p in sorted(args.tokenizer.iterdir())
                            if p.name in ['tokenizer.json', 'tokenizer_config.json',
                                          'special_tokens_map.json', 'sentencepiece.bpe.model']},
        'transformers_version': transformers.__version__,
        'tokenizers_version': tokenizers.__version__,
        'environment_note': 'Local Mac libraries differ from Windows training. The loader emitted a generic Mistral-regex warning for this saved XLM-R tokenizer; no corrective tokenizer flags were applied. These counts are a local diagnostic, not verified Windows token parity.',
        'max_length': args.max_length, 'special_tokens': special, 'text_token_budget': budget,
        'interpretation': 'Role tags use ordinary subwords and consume the same fixed budget. Changes include speaker information and displaced content; this does not isolate pure role semantics. Head+tail still omits middle tokens for over-budget conversations.',
        'views': {},
    }
    for view in ['pooled', 'en', 'silver_kk']:
        mask = np.ones(len(rows), dtype=bool) if view == 'pooled' else np.array(parts) == view
        old, new = lengths['contents'][mask], lengths['role_tags'][mask]
        modes = {}
        for mode, values in [('contents', old), ('role_tags', new)]:
            modes[mode] = {
                'n': len(values), 'over_budget': int((values > budget).sum()),
                'mean_text_tokens': float(values.mean()),
                'median_text_tokens': float(np.median(values)),
                'p90_text_tokens': float(np.percentile(values, 90)),
                'mean_omitted_text_tokens': float(np.maximum(values - budget, 0).mean()),
            }
        result['views'][view] = {
            **modes,
            'newly_over_budget': int(((old <= budget) & (new > budget)).sum()),
            'mean_token_length_change': float((new - old).mean()),
        }
    args.out.mkdir(parents=True)
    (args.out / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({view: {mode: result['views'][view][mode]['over_budget']
                            for mode in ['contents', 'role_tags']}
                      for view in result['views']}, indent=2))


if __name__ == '__main__':
    main()
