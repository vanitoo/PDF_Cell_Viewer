import unittest
import numpy as np
from autotune_multi import split_pages, aggregate, consensus, registration, normalize_cells

class MultiTests(unittest.TestCase):
    def test_split(self):
        for n in (1,2,7,26,58):
            a,b=split_pages(n,5,'all')
            self.assertFalse(set(a)&set(b))
            self.assertEqual(sorted(a+b),list(range(1,n+1)))
            if n>1:self.assertTrue(b)
        self.assertEqual(len(split_pages(58,5,'2')[1]),2)

    def test_equal_file_weight(self):
        rows=[dict(file='a',score=1.)]*10+[dict(file='b',score=0.)]
        self.assertAlmostEqual(aggregate(rows)['score'],.375)

    def test_consensus_and_rejection(self):
        def page(n,cells):
            return dict(file='a' if n<3 else 'b',page=n,result=dict(width=100,height=100,cells=[dict(box=b) for b in cells],metrics=dict(score=.8)))
        common=[10,10,30,30]
        details=[page(1,[common,[50,50,60,60]]),page(2,[common,common]),page(3,[common]),page(4,[common])]
        regs=[dict(accepted=True,matrix=np.eye(2,3).tolist()) for _ in details]
        fields,ranked=consensus(details,regs,.8,.55,details[0])
        self.assertEqual(len(fields),1)
        self.assertEqual(fields[0]['box'],[.1,.1,.3,.3])
        self.assertEqual(max(x['votes'] for x in ranked),4)
        regs[3]['accepted']=False
        fields,_=consensus(details,regs,.8,.55,details[0])
        self.assertEqual(fields,[])

    def test_inverse_transform(self):
        r=dict(width=720,height=1020,cells=[dict(box=[82,122,154,224])])
        b=normalize_cells(r,[[1,0,10],[0,1,20]])[0]
        np.testing.assert_allclose(b,[.1,.1,.2,.2])

if __name__=='__main__':unittest.main()
