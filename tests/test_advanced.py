import tempfile
import unittest
from pathlib import Path
from tokenizer import Tokenizer
from nexora.models.transformer import Nexora
from nexora.advanced import OutputLoRA, quantize, load_quantized

class AdvancedTests(unittest.TestCase):
    def setUp(self):
        self.model=Nexora(list("abc"),hidden=4,context=3,heads=2,layers=1)
        self.model.tokenizer=Tokenizer(list("abc"))

    def test_adapter_freezes_base_and_merges(self):
        before=[p.x for p in self.model.params]
        adapter=OutputLoRA(self.model,rank=2)
        adapter.train("abcabc",epochs=1)
        self.assertEqual(before,[p.x for p in self.model.params])
        expected=[v.x for v in adapter.forward([0,1])]
        adapter.merge()
        actual=[v.x for v in self.model.forward([0,1])]
        for a,b in zip(expected,actual):
            self.assertAlmostEqual(a,b)

    def test_quantized_and_adapter_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            base,quant,ad=[str(Path(d)/n) for n in ("base.json","q.json","a.json")]
            self.model.save(base)
            quantize(base,quant,8)
            q=load_quantized(quant)
            self.assertEqual(len(q.params),len(self.model.params))
            self.assertLess(max(abs(a.x-b.x) for a,b in zip(q.params,self.model.params)),0.01)
            adapter=OutputLoRA(self.model)
            adapter.train("abcabc")
            adapter.save(ad)
            loaded=OutputLoRA.load(self.model,ad)
            self.assertEqual([v.x for v in adapter.forward([0,1])],[v.x for v in loaded.forward([0,1])])

if __name__=="__main__":
    unittest.main()
