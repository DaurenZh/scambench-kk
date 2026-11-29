"""Prefix construction must not expose labels, roles or future contents."""
import unittest
from export_xlmr_scores import diagnostic_prefixes


class PrefixTests(unittest.TestCase):
 def test_only_available_contents_enter_model(self):
  cases=[dict(expected_risk='SCAM',messages=[dict(role='assistant',content='Hello',label='SCAM'),dict(role='user',content='Send a secret')]),
         dict(messages=[dict(content='Second independent conversation')])]
  self.assertEqual(diagnostic_prefixes(cases),['Hello','Hello\nSend a secret','Second independent conversation'])
 def test_invalid_empty_or_missing_contents_are_rejected(self):
  for messages in [[],[dict(role='user')],[dict(content=None)]]:
   with self.assertRaises(ValueError):diagnostic_prefixes([dict(messages=messages)])


if __name__=='__main__':unittest.main()
