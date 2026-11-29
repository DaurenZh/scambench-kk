"""Guard score normalization and dev-only weight selection."""
import unittest
import numpy as np
from combine_risk_models import softmax,select_weight
from translate_expansion import chunks


class BlendTests(unittest.TestCase):
 def test_softmax_is_stable_and_rejects_invalid_scores(self):
  p=softmax([[10000,9999,9998]])
  self.assertAlmostEqual(float(p.sum()),1)
  self.assertEqual(int(p.argmax()),0)
  with self.assertRaises(ValueError):softmax([[float('nan'),0,0]])
 def test_weight_can_select_endpoint_and_ties_are_deterministic(self):
  good=np.eye(3);bad=np.roll(good,1,axis=1)
  best,_=select_weight([0,1,2],[0,1,2],good,good,bad,bad)
  self.assertEqual(best['xlmr_weight'],0)
  best,_=select_weight([0,1,2],[0,1,2],good,good,good,good)
  self.assertEqual(best['xlmr_weight'],0)
 def test_chunking_does_not_lose_text_or_split_placeholders(self):
  text='hello '*70+' Z123Q '+'world '*80
  parts=chunks(text)
  self.assertEqual(''.join(parts),text)
  self.assertEqual(sum('Z123Q' in p for p in parts),1)


if __name__=='__main__':unittest.main()
