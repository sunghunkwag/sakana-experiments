import unittest
import torch
from vendor.theta_tokenizer import ThetaTokenizer

class TestTheta(unittest.TestCase):
    def test_wide_packed_and_integer(self):
        tok=ThetaTokenizer()
        w={'wide':torch.arange(600,dtype=torch.float32).reshape(2,300),
           'narrow':torch.arange(514,dtype=torch.float32).reshape(257,2),
           'bias':torch.arange(33,dtype=torch.float32), 'counter':torch.tensor(7)}
        t,m,p=tok.tokenize(w)
        self.assertEqual(t.shape, (8,256))
        self.assertEqual(p.shape, (8,3))
        self.assertEqual(int(m.sum()),1147)
        back=tok.detokenize(t,m,p,w)
        self.assertTrue(all(torch.equal(back[k],v) for k,v in w.items()))
        with self.assertRaises(ValueError):
            tok.detokenize(t,m,p.flip(0),w)

if __name__=='__main__': unittest.main()
