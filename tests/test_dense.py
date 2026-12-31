import unittest
from nexora.core.dense import Tensor

class DenseTests(unittest.TestCase):
    def test_matmul_backward(self):
        a=Tensor([[1,2],[3,4]],True)
        b=Tensor([[2],[1]],True)
        y=a@b
        self.assertEqual(y.data,[4.,10.])
        y.sum().backward()
        self.assertEqual(a.grad,[2.,1.,2.,1.])
        self.assertEqual(b.grad,[4.,6.])

    def test_shared_graph_and_accumulation(self):
        x=Tensor([2.,3.],True)
        y=(x*x+x).sum()
        y.backward()
        self.assertEqual(x.grad,[5.,7.])
        y.backward()
        self.assertEqual(x.grad,[10.,14.])
        x.zero_grad()
        self.assertEqual(x.grad,[0.,0.])

    def test_scalar_broadcast(self):
        x=Tensor([1.,2.,3.],True)
        s=Tensor(2.,True)
        (x*s).sum().backward()
        self.assertEqual(x.grad,[2.,2.,2.])
        self.assertEqual(s.grad,[6.])

    def test_shapes(self):
        with self.assertRaises(ValueError):
            Tensor([[1],[2,3]])
        with self.assertRaises(ValueError):
            Tensor([[1,2]])@Tensor([[1,2]])
        with self.assertRaises(ValueError):
            Tensor([1,2]).reshape(3)

    def test_reshape_tanh(self):
        x=Tensor([0.,0.],True)
        x.reshape(1,2).tanh().sum().backward()
        self.assertEqual(x.grad,[1.,1.])

if __name__=="__main__":
    unittest.main()
