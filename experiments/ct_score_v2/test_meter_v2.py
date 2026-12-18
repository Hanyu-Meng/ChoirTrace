import math
from pathlib import Path
import sys,unittest
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent/'ct_score')]
import meter_v2 as m
from score_read import read_score
from score_xml_v2 import to_xml

def song(pulse=80,quarters=48):
    return [(f,p,t*60/pulse,(t+1)*60/pulse)
            for t in range(quarters) for f,p in zip('SATB',[72,65,55,43])]

class MeterTests(unittest.TestCase):
    def test_choices(self):
        a=m.candidates(song())
        self.assertEqual(a['x'].shape[0],18)
        self.assertTrue(np.isfinite(a['x']).all())
        self.assertEqual([(f,r) for f,r,k in a['choices']],m.OPTIONS)
        for idx,(f,r) in enumerate(m.OPTIONS):
            d=m.decode(a,idx)
            s=read_score(to_xml(d),{})
            self.assertEqual(s['meter'],f)
            self.assertEqual(s['bars'],d['bars'])
            self.assertEqual(sorted(d['notes']),sorted(s['notes']))
            self.assertAlmostEqual(d['bpm'],a['pulse']*r)
    def test_bar_capacity(self):
        a=m.candidates(song())
        self.assertAlmostEqual(a['pulse'],80,delta=.15)
        for meter,n in [('4/4',12),('4/2',6),('2/2',12)]:
            d=m.decode(a,m.OPTIONS.index((meter,1.)))
            self.assertEqual(len(d['bars']),n)
            self.assertEqual(d['bars'][1],m.width(meter))
    def test_fast(self):
        a=m.candidates(song(100))
        d=m.decode(a,m.OPTIONS.index(('2/2',2.)))
        self.assertGreater(d['bpm'],180)
        self.assertEqual(len(d['bars']),24)
    def test_sanity(self):
        self.assertFalse(m.decode(m.candidates([]),0)['notes'])
        for x in [('S',60,1,0),('X',60,1,2),('A',40,0,math.inf)]:
            with self.assertRaises(ValueError): m.candidates([x])
    def test_single(self):
        a=m.candidates([('T1',67,2.5,3.8)])
        self.assertTrue(np.isfinite(a['x']).all())
    def test_vote_order(self):
        tables={'0':np.array([[1,2,0,.5,0],[-1,-1,0,0,.3],[-1,-1,0,0,.9]])}
        self.assertTrue(np.allclose(m.vote(tables,np.asarray([[.6],[.2]])),[.9,.3]))

if __name__=='__main__':unittest.main()
