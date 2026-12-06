"""CPU-only inference stubs exercise saved role/window policies without HF loads."""
import contextlib
import copy
import hashlib
import types
import unittest

import numpy as np
from export_xlmr_scores import diagnostic_prefixes, diagnostic_rows, infer_logits, partition_names
from live_risk_demo import LiveRiskModel
from train_transformer import CLASSES


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
    def __getitem__(self, key):
        return Tensor(self.values[key])
    def to(self, device):
        return self
    def float(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.values
    def tolist(self):
        return self.values.tolist()


class Tokenizer:
    def __init__(self):
        self.seen = []
    def __call__(self, texts, **kwargs):
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        self.seen.extend(texts)
        values = [[int(v) if v.lstrip('-').isdigit() else {'[USER]': 200, '[ASSISTANT]': 201, '[TOOL]': 202, '[SYSTEM]': 203}.get(v, 300)
                   for v in text.split()] for text in texts]
        return {'input_ids': values[0] if single else values}
    def num_special_tokens_to_add(self, pair=False):
        return 2
    def build_inputs_with_special_tokens(self, ids):
        return [100, *ids, 101]
    def convert_ids_to_tokens(self, ids):
        return [str(v) for v in ids]


def collator(rows):
    assert len(rows) == 1
    row = rows[0]
    padding = (-len(row['input_ids'])) % 8
    return {'input_ids': Tensor([[*row['input_ids'], *([0] * padding)]]),
            'attention_mask': Tensor([[*row['attention_mask'], *([0] * padding)]]),
            'labels': Tensor([row['labels']])}


class Model:
    def __init__(self, logits):
        self.logits = list(logits)
        self.seen = []
    def __call__(self, **inputs):
        self.seen.append(inputs)
        return types.SimpleNamespace(logits=Tensor([self.logits[len(self.seen) - 1]]))


TORCH = types.SimpleNamespace(inference_mode=contextlib.nullcontext)


def live_model(logits, input_format='contents', context_policy='head_tail'):
    model = LiveRiskModel.__new__(LiveRiskModel)
    model.backend = 'xlmr'; model.device = 'cpu'; model.torch = TORCH
    model.max_length = 8; model.input_format = input_format
    model.context_policy = context_policy; model.window_overlap = 2
    model.metadata = {'backend': 'xlmr', 'device': 'cpu', 'classes': CLASSES}
    model.tokenizer = Tokenizer(); model.collator = collator; model.model = Model(logits)
    return model


class ExportTests(unittest.TestCase):
    def test_dev_only_partition_selection_excludes_test(self):
        self.assertEqual(partition_names('dev_only'), ['dev_en', 'dev_silver'])
        self.assertEqual(partition_names('test_only'), ['test_en', 'test_kk'])
        self.assertEqual(len(partition_names('all')), 4)
        with self.assertRaises(ValueError):partition_names('future')
    def test_diagnostic_rows_preserve_roles_without_future_or_labels(self):
        cases = [{'expected_risk': 'SCAM', 'messages': [
            {'role': 'assistant', 'content': '0', 'expected_risk': 'SCAM'},
            {'role': 'tool', 'content': '1', 'decision': 'refuse'}]}]
        before = copy.deepcopy(cases)
        rows = diagnostic_rows(cases)
        self.assertEqual(rows[0], {'text': '0', 'messages': [{'role': 'assistant', 'content': '0'}], 'label': 0})
        self.assertEqual(rows[1]['messages'][-1], {'role': 'tool', 'content': '1'})
        self.assertEqual(diagnostic_prefixes(cases), ['0', '0\n1'])
        self.assertEqual(cases, before)
    def test_export_aggregates_windows_once_per_conversation(self):
        rows = [{'text': '0 1 2 3 4 5 6 7 8 9', 'label': 2}, {'text': '1', 'label': 1}]
        model = Model([[6, 0, 0], [0, 0, 10], [0, 7, 0]])
        values = infer_logits(rows, Tokenizer(), model,
            {'max_length': 8, 'context_policy': 'sliding_window', 'window_overlap': 2},
            collator=collator, torch_module=TORCH)
        self.assertEqual(values, [[3, 0, 5], [0, 7, 0]])
        self.assertTrue(all(set(inputs) == {'input_ids', 'attention_mask'} for inputs in model.seen))
    def test_export_role_policy_uses_source_messages(self):
        rows = [{'text': 'flat text is excluded', 'messages': [{'role': 'user', 'content': '1 2'}], 'label': 2}]
        tokenizer = Tokenizer()
        infer_logits(rows, tokenizer, Model([[0, 0, 1]]), {'max_length': 8, 'input_format': 'role_tags'},
                     collator=collator, torch_module=TORCH)
        self.assertEqual(tokenizer.seen, ['[USER]\n1 2'])
    def test_export_legacy_policy_has_one_head_tail_window(self):
        model = Model([[0, 1, 2]])
        result = infer_logits([{'text': '0 1 2 3 4 5 6 7 8 9', 'label': 2}], Tokenizer(), model,
                             {'max_length': 8}, collator=collator, torch_module=TORCH)
        self.assertEqual(result, [[0, 1, 2]])
        self.assertEqual(model.seen[0]['input_ids'].tolist(), [[100, 0, 1, 2, 7, 8, 9, 101]])


class LiveContextTests(unittest.TestCase):
    def test_live_sliding_prediction_uses_all_windows(self):
        model = live_model([[6, 0, 0], [0, 0, 10]], context_policy='sliding_window')
        result = model.predict([{'role': 'user', 'content': '0 1 2 3 4 5 6 7 8 9'}])
        self.assertEqual(result['risk'], 'SCAM')
        self.assertEqual(result['raw_scores'], {'LEGITIMATE': 3., 'SUSPICIOUS': 0., 'SCAM': 5.})
        processing = result['preprocessing']
        self.assertEqual(processing['window_count'], 2)
        self.assertFalse(processing['truncated'])
        self.assertEqual(processing['token_ids'], [100, 0, 1, 2, 3, 4, 5, 101])
        self.assertIn('First window only', processing['preview_scope'])
        self.assertEqual(processing['all_windows_used_tokens'], 16)
        self.assertTrue(all('labels' not in inputs for inputs in model.model.seen))
    def test_live_role_input_hash_and_policy_reflect_actual_text(self):
        model = live_model([[0, 1, 0]], input_format='role_tags')
        messages = [{'role': 'user', 'content': '1 2', 'expected_risk': 'SCAM'}]
        result = model.predict(messages)
        self.assertEqual(result['input_sha256'], hashlib.sha256(b'[USER]\n1 2').hexdigest())
        self.assertTrue(all(text == '[USER]\n1 2' for text in model.tokenizer.seen))
        self.assertIn('[ROLE]', result['preprocessing']['policy'])
        self.assertEqual(result['preprocessing']['input_format'], 'role_tags')
    def test_live_missing_legacy_settings_keep_original_prediction_and_hash(self):
        model = live_model([[0, 0, 2]])
        del model.input_format; del model.context_policy; del model.window_overlap
        result = model.predict([{'content': '0 1 2 3 4 5 6 7 8 9'}])
        self.assertEqual(result['risk'], 'SCAM')
        self.assertEqual(result['input_sha256'], hashlib.sha256(b'0 1 2 3 4 5 6 7 8 9').hexdigest())
        self.assertEqual(result['preprocessing']['token_ids'], [100, 0, 1, 2, 7, 8, 9, 101])
        self.assertTrue(result['preprocessing']['truncated'])
        self.assertEqual(result['preprocessing']['window_count'], 1)
    def test_live_role_policy_rejects_missing_speaker_instead_of_guessing(self):
        model = live_model([[0, 0, 2]], input_format='role_tags')
        with self.assertRaisesRegex(ValueError, 'explicit'):
            model.predict([{'content': '1 2'}])


if __name__ == '__main__':
    unittest.main()
