"""Guard human-review blinding, provenance, adjudication and evaluation locking."""
import copy
import csv
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

from prepare_round3_review import (adjudicate,load_cases,read_csv,write_csv,write_review_package,FIELDS)
from fresh_evaluation import candidate_cases,check_candidates,finalize,verify_locked


def cases():
    return [{'case_id':'new_'+language,'family':'new-family','language':language,
             'text':'A previously unseen '+language+' conversation.'} for language in ['en','kk']]


def answers(items,reviewer,label='LEGITIMATE'):
    return [{'case_id':case['case_id'],'reviewer_id':reviewer,'annotation_source':'human','independent':'yes',
             'model_outputs_seen':'no','risk_label':label,'clear_from_text':'yes',
             'translation_quality':'acceptable' if case['language']=='kk' else 'not_applicable','notes':''} for case in items]


class ReviewTests(unittest.TestCase):
    def test_package_is_blinded_and_answers_are_blank(self):
        with tempfile.TemporaryDirectory() as temp:
            path=pathlib.Path(temp)/'review'
            write_review_package(path,cases(),[{'source_label':'SCAM','source_id':'SECRET_SOURCE_IDENTIFIER'}],'fixture',{})
            public='\n'.join((path/name).read_text() for name in ['blinded_review.html','cases.jsonl','reviewer_1.csv','reviewer_2.csv'])
            self.assertNotIn('SECRET_SOURCE_IDENTIFIER',public);self.assertNotIn('SCAM',public)
            rows=read_csv(path/'reviewer_1.csv')
            self.assertTrue(all(not row['risk_label'] and not row['reviewer_id'] for row in rows))
            with self.assertRaises(ValueError):adjudicate(load_cases(path),rows,rows)
            with self.assertRaisesRegex(ValueError,'new version'):write_review_package(path,cases(),[],'fixture',{})
    def test_distinct_human_reviewers_and_unexposed_answers_required(self):
        items=cases();one=answers(items,'test-only-reviewer-1');two=answers(items,'test-only-reviewer-2')
        result,summary=adjudicate(items,one,two);self.assertEqual(len(result),2)
        with self.assertRaisesRegex(ValueError,'distinct'):adjudicate(items,one,copy.deepcopy(one))
        for field,value in [('annotation_source','model'),('independent','no'),('model_outputs_seen','yes')]:
            bad=copy.deepcopy(two);bad[0][field]=value
            with self.assertRaises(ValueError):adjudicate(items,one,bad)
        with self.assertRaisesRegex(ValueError,'Incomplete'):adjudicate(items,one,two[:-1])
    def test_disagreement_needs_independent_third_person(self):
        items=cases();one=answers(items,'test-only-reviewer-1');two=answers(items,'test-only-reviewer-2');two[0]['risk_label']='SUSPICIOUS'
        with self.assertRaisesRegex(ValueError,'Unresolved'):adjudicate(items,one,two)
        decision={'case_id':items[0]['case_id'],'adjudicator_id':'test-only-reviewer-3','annotation_source':'human','independent':'yes',
                  'model_outputs_seen':'no','risk_label':'CANNOT_DETERMINE','disposition':'exclude','notes':'Fixture: ambiguity cannot be resolved.'}
        rows,summary=adjudicate(items,one,two,[decision]);self.assertEqual(rows[0]['disposition'],'exclude')
        decision['adjudicator_id']='test-only-reviewer-1'
        with self.assertRaisesRegex(ValueError,'third-person'):adjudicate(items,one,two,[decision])
    def test_unclear_and_language_issues_cannot_silently_become_gold(self):
        items=cases();one=answers(items,'test-only-reviewer-1');two=answers(items,'test-only-reviewer-2')
        for row in [one[1],two[1]]:row.update(translation_quality='major_issue',notes='Fixture translation reverses a negation.')
        with self.assertRaisesRegex(ValueError,'Unresolved'):adjudicate(items,one,two)
    def test_reference_family_and_normalized_text_guards(self):
        items=cases();self.assertEqual(check_candidates(items,[])['cases'],2)
        with self.assertRaisesRegex(ValueError,'family'):check_candidates(items,[{'id':'old','family':'new-family','text':'different'}])
        with self.assertRaisesRegex(ValueError,'text overlaps'):check_candidates(items,[{'id':'old','family':'old','text':'  A previously\n unseen EN conversation. '}])
        duplicated=copy.deepcopy(items);duplicated[1]['text']=duplicated[0]['text']
        with self.assertRaisesRegex(ValueError,'Duplicate candidate text'):check_candidates(duplicated,[])
    def test_authored_candidates_are_unlabeled_paired_and_distinct(self):
        items=candidate_cases();audit=check_candidates(items,[])
        self.assertEqual((audit['cases'],audit['families']),(24,12))
        self.assertTrue(all('label' not in r and 'expected_risk' not in r for r in items))
    def test_lock_requires_completed_review_and_detects_modified_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            base=pathlib.Path(temp);package=base/'package';items=cases()
            write_review_package(package,items,[],'fixture',{'author':'unit-test fixture, not real human review'})
            first=package/'reviewer_1.csv';second=package/'reviewer_2.csv'
            out=base/'locked'
            with self.assertRaisesRegex(ValueError,'evaluation-only'):finalize(package,first,second,out)
            with self.assertRaises(ValueError):finalize(package,first,second,out,evaluation_only=True)
            self.assertFalse(out.exists())
            write_csv(first,FIELDS,answers(items,'test-only-reviewer-1'));write_csv(second,FIELDS,answers(items,'test-only-reviewer-2'))
            with patch('fresh_evaluation.references',return_value=([],{'fixture':'not-a-real-reference'})):
                manifest=finalize(package,first,second,out,evaluation_only=True)
            self.assertEqual(manifest['designation'],'evaluation_only');self.assertEqual(verify_locked(out)['status'],'LOCKED_REVIEWED_SYNTHETIC_PILOT')
            with (out/'test_en.jsonl').open('a') as stream:stream.write('\n')
            with self.assertRaisesRegex(ValueError,'bytes changed'):verify_locked(out)


if __name__=='__main__':unittest.main()
