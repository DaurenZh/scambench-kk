"""Guard exact role inputs, complete windows and conversation-level evaluation."""
import copy
import unittest

import numpy as np
from train_transformer import (EncodedRows, aggregate_logits, argument_parser,
                               input_text, sliding_ranges, training_protocol,
                               validate_arguments, development_metrics, CLASSES)


class Tokenizer:
    def __init__(self):
        self.texts = None
    def __call__(self, texts, **kwargs):
        self.texts = texts
        return {"input_ids": [[int(value) for value in text.split()] for text in texts]}
    def num_special_tokens_to_add(self, pair=False):
        return 2
    def build_inputs_with_special_tokens(self, tokens):
        return [100] + tokens + [101]


def arguments(*extra):
    return argument_parser().parse_args(['train', '--output', 'fixture', *extra])


class ContextTests(unittest.TestCase):
    def test_development_reports_language_slices_and_both_binary_error_types(self):
        rows=[dict(label=0,language='en'),dict(label=1,language='kk'),dict(label=2,language='kk')]
        result=development_metrics([[0,0,2],[2,0,0],[0,0,2]],rows,CLASSES)
        self.assertEqual(result['attack_misses'],1)
        self.assertEqual(result['legitimate_false_alarms'],1)
        self.assertEqual(result['kk_attack_misses'],1)
        self.assertEqual(result['en_legitimate_false_alarms'],1)
        self.assertEqual(result['kk_scam_recall'],1)
    def test_legacy_input_and_head_tail_are_unchanged(self):
        row = {'text': '0 1 2 3 4 5 6 7 8 9', 'label': 2}
        encoded = EncodedRows([row], Tokenizer(), 8)
        self.assertEqual(encoded[0], {'input_ids': [100, 0, 1, 2, 7, 8, 9, 101],
                                     'attention_mask': [1] * 8, 'labels': 2})
        self.assertEqual(encoded.conversation_indices, [0])
        self.assertEqual(encoded.truncated, 1)
    def test_exact_roles_ignore_annotation_and_unrelated_flat_text(self):
        row = {'text': 'SOURCE LABEL MUST NOT ENTER ROLE INPUT', 'label': 2,
               'messages': [{'role': 'user', 'content': 'First\nmessage', 'expected_risk': 'SCAM'},
                            {'role': 'tool', 'content': 'Tool result', 'decision': 'refuse'},
                            {'role': 'assistant', 'content': 'Reply'}]}
        before = copy.deepcopy(row)
        self.assertEqual(input_text(row, 'role_tags'),
                         '[USER]\nFirst\nmessage\n[TOOL]\nTool result\n[ASSISTANT]\nReply')
        self.assertEqual(row, before)
        self.assertEqual(input_text(row), row['text'])
    def test_missing_or_invalid_exact_messages_are_rejected(self):
        for row in [{'text': 'line one\nline two'}, {'messages': []},
                    {'messages': [{'content': 'speaker is unknown'}]},
                    {'messages': [{'role': 'user', 'content': None}]},
                    {'messages': [{'role': 'admin', 'content': 'x'}]}]:
            with self.assertRaises(ValueError):
                input_text(row, 'role_tags')
    def test_sliding_windows_cover_every_content_token_and_preserve_mapping(self):
        rows = [{'text': '0 1 2 3 4 5 6 7 8 9', 'label': 2},
                {'text': '10 11', 'label': 0}]
        encoded = EncodedRows(rows, Tokenizer(), 8,
                              context_policy='sliding_window', window_overlap=2)
        self.assertEqual(encoded.window_ranges, [(0, 6), (4, 10), (0, 2)])
        self.assertEqual(encoded.conversation_indices, [0, 0, 1])
        self.assertEqual([r['labels'] for r in encoded.rows], [2, 2, 0])
        self.assertEqual(encoded.truncated, 0)
        self.assertEqual(encoded.over_budget, 1)
        retained = set(value for r in encoded.rows[:2] for value in r['input_ids'][1:-1])
        self.assertEqual(retained, set(range(10)))
        self.assertTrue(all(len(r['input_ids']) <= 8 for r in encoded.rows))
    def test_short_and_empty_inputs_get_one_window(self):
        self.assertEqual(sliding_ranges(0, 6, 2), [(0, 0)])
        self.assertEqual(sliding_ranges(6, 6, 2), [(0, 6)])
        self.assertEqual(sliding_ranges(7, 6, 2), [(0, 6), (4, 7)])
        self.assertEqual(sliding_ranges(12, 6, 0), [(0, 6), (6, 12)])
        for overlap in [-1, 6, 7]:
            with self.assertRaises(ValueError):
                sliding_ranges(12, 6, overlap)
    def test_mean_logits_produce_one_output_per_conversation(self):
        logits = [[.8, 0, 0], [0, 0, 2], [0, 2, 1]]
        combined = aggregate_logits(logits, [0, 0, 1], 2)
        np.testing.assert_allclose(combined, [[.4, 0, 1], [0, 2, 1]])
        self.assertEqual(combined.argmax(-1).tolist(), [2, 1])
        self.assertEqual(len(combined), 2)
    def test_bad_window_mapping_and_nonfinite_logits_are_rejected(self):
        cases = [([[1, 2, 3]], [0], 2), ([[1, 2, 3]], [1], 1),
                 ([[1, 2, float('nan')]], [0], 1), ([[1, 2, 3]], [], 1)]
        for logits, indices, count in cases:
            with self.assertRaises(ValueError):
                aggregate_logits(logits, indices, count)
    def test_legacy_schedule_defaults_remain_epoch_budgeted(self):
        args = arguments()
        validate_arguments(args)
        protocol = training_protocol(args)
        self.assertEqual(protocol['max_steps'], -1)
        self.assertEqual(protocol['warmup_ratio'], .1)
        self.assertEqual(protocol['warmup_steps'], 0)
        self.assertEqual(protocol['learning_rate'], 2e-5)
        self.assertEqual(args.input_format, 'contents')
        self.assertEqual(args.context_policy, 'head_tail')
    def test_fixed_budget_and_schedule_are_independent_of_epoch_count(self):
        args = arguments('--max-updates', '1000', '--eval-every-updates', '250',
                         '--warmup-updates', '100', '--epochs', '8')
        validate_arguments(args)
        protocol = training_protocol(args)
        args.epochs = 1
        self.assertEqual(training_protocol(args), protocol)
        self.assertEqual(protocol['max_steps'], 1000)
        self.assertEqual(protocol['eval_strategy'], 'steps')
        self.assertEqual(protocol['eval_steps'], 250)
        self.assertEqual(protocol['warmup_steps'], 100)
        self.assertEqual(protocol['warmup_ratio'], 0)
    def test_invalid_budgets_cannot_silently_change_comparisons(self):
        cases = [('--max-updates', '0', '--eval-every-updates', '1'),
                 ('--max-updates', '1000'),
                 ('--max-updates', '1000', '--eval-every-updates', '250', '--early-stopping-patience', '2'),
                 ('--max-updates', '100', '--eval-every-updates', '250'),
                 ('--eval-every-updates', '250'),
                 ('--max-updates', '100', '--eval-every-updates', '25', '--warmup-updates', '101'),
                 ('--learning-rate', 'nan'),
                 ('--context-policy', 'sliding_window', '--max-length', '64')]
        for values in cases:
            with self.assertRaises(ValueError, msg=str(values)):
                validate_arguments(arguments(*values))
    def test_pinned_revision_and_smoke_use_explicit_settings(self):
        args = arguments('--model-revision', 'fixed-commit', '--max-updates', '1000',
                         '--eval-every-updates', '250', '--smoke')
        self.assertEqual(args.model_revision, 'fixed-commit')
        protocol = training_protocol(args)
        self.assertEqual(protocol['max_steps'], 2)
        self.assertEqual(protocol['eval_steps'], 1)


if __name__ == '__main__':
    unittest.main()
