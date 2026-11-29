"""Guard the new partition-cleaning and expansion data boundary."""
import copy
import unittest
from prepare_next_round import clean_sets, fingerprint


def fixture():
    sets={}
    for name in ['train_en','train_silver','dev_en','dev_silver','test_en','test_kk']:
        group='test' if name.startswith('test') else name
        sets[name]=[dict(id=f'{name}-{i}',family=f'{group}-{i}',text=f'{name} message {i}',
                         label=i,decision=['engage_legitimate','audit','refuse'][i]) for i in range(3)]
    return sets


class CleaningTests(unittest.TestCase):
    def test_remove_entire_training_family_and_linked_silver_preserve_held_rows(self):
        sets=fixture()
        for n in ['train_en','train_silver']:
            sets[n].append(dict(sets[n][0],id=n+'-remove',family='shared-training-family',text='unique sibling'))
        sets['train_en'][-1]['text']='same   text\n'
        sets['dev_en'][0]['text']='same text'
        before=copy.deepcopy(sets)
        cleaned,removed=clean_sets(sets)
        self.assertEqual(removed,{'shared-training-family'})
        self.assertEqual(sets,before)
        for name in ['dev_en','dev_silver','test_en','test_kk']:self.assertEqual(cleaned[name],before[name])
        for name in ['train_en','train_silver']:self.assertFalse(any(r['family'] in removed for r in cleaned[name]))

    def test_fingerprint_normalizes_whitespace_but_not_words(self):
        self.assertEqual(fingerprint('a\n b'),fingerprint('a b'))
        self.assertNotEqual(fingerprint('a b'),fingerprint('a c'))

    def test_rejects_family_leakage_even_if_texts_differ(self):
        sets=fixture();sets['train_en'][0]['family']=sets['dev_en'][0]['family']
        with self.assertRaisesRegex(ValueError,'crosses'):clean_sets(sets)


if __name__=='__main__':unittest.main()
