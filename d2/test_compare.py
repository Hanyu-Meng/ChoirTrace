import unittest
from unittest.mock import patch
from . import compare as c


class Comparison(unittest.TestCase):
    def test_validation_only(self):
        with self.assertRaises(ValueError): c.match('test','left','right')

    def test_matched_contrast(self):
        ref=[('A1',60,0.,1.),('T1',64,0.,1.)]
        bad=[('T1',60,0.,1.),('A1',64,0.,1.)]
        cfg=dict.fromkeys(('clip_sha','lr','seed','steps','accum','rank','muscriptor','mert','weight'),1)
        def row(pred):
            rec=dict(id='1',group='work',predictions=pred,scores=c.evaluate([(ref,pred)]))
            return dict(records=[rec],excluded={}),cfg.copy(),'sha'
        a,b=row(bad),row(ref)
        with patch.object(c,'validated',side_effect=[a,b,a,b]),patch.object(c,'protocol',return_value={}), \
             patch.object(c.ev,'subset',return_value=[('1','work',None,ref,0.)]):
            result=c.match('val','left','right')
            self.assertEqual(result['macro_onset_f1']['delta'],1.)
            self.assertEqual(result['attribution']['accuracy_delta'],1.)
            b[1]['clip_sha']=2
            with self.assertRaisesRegex(ValueError,'unmatched'): c.match('val','left','right')

