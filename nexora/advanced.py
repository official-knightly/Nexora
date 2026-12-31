"""Reference output-head LoRA and weight-only quantization (CPU)."""
import json
import math
from pathlib import Path
from .core.tensor import Value, softmax
from .models.transformer import Nexora

def quantize(source, destination, bits=8):
    """Store symmetric per-tensor integer weights; 4-bit values use JSON integers."""
    if bits not in (4, 8):
        raise ValueError("bits must be 4 or 8")
    data = json.loads(Path(source).read_text(encoding="utf-8"))
    if data.get("version") != 4:
        raise ValueError("Expected a version 4 float checkpoint")
    weights = data.pop("weights")
    limit = (1 << (bits-1))-1
    scale = max((abs(w) for w in weights), default=0.) / limit or 1.
    data["quantization"] = {"bits": bits, "scale": scale,
        "values": [max(-limit,min(limit,round(w/scale))) for w in weights]}
    Path(destination).write_text(json.dumps(data),encoding="utf-8")

def load_quantized(path):
    """Dequantize into float Values for inference; not an integer compute kernel."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    q = data.pop("quantization")
    if q["bits"] not in (4,8) or not math.isfinite(q["scale"]) or q["scale"] <= 0:
        raise ValueError("Invalid quantization metadata")
    limit = (1 << (q["bits"]-1))-1
    if any(type(v) is not int or abs(v)>limit for v in q["values"]):
        raise ValueError("Invalid quantized values")
    weights = [v*q["scale"] for v in q["values"]]
    model = Nexora(data["chars"],data["hidden"],data["context"],data["heads"],data["layers"])
    from tokenizer import Tokenizer
    model.tokenizer = Tokenizer(data["chars"],data["merges"])
    if data.get("version") != 4 or len(weights)!=len(model.params):
        raise ValueError("Incompatible quantized checkpoint")
    for p,w in zip(model.params,weights):
        p.x=w
    return model

class OutputLoRA:
    """Low-rank delta on the output projection only; base weights stay frozen."""
    def __init__(self, model, rank=2, alpha=4., seed=42):
        import random
        if rank<1 or not math.isfinite(alpha) or alpha<=0:
            raise ValueError("Invalid LoRA rank or alpha")
        self.model,self.rank,self.alpha=model,rank,alpha
        rng=random.Random(seed)
        self.a=[[Value(rng.uniform(-0.01,0.01)) for _ in range(rank)] for _ in range(model.hidden)]
        self.b=[[Value(0.) for _ in model.chars] for _ in range(rank)]
        self.params=[v for row in self.a+self.b for v in row]
        self.base=model.output

    def forward(self,tokens):
        # Construct the differentiable effective output matrix for this pass.
        scale=self.alpha/self.rank
        self.model.output=[[self.base[i][j]+scale*sum(self.a[i][k]*self.b[k][j] for k in range(self.rank))
                            for j in range(len(self.model.chars))] for i in range(self.model.hidden)]
        try:
            return self.model.forward(tokens)
        finally:
            self.model.output=self.base

    def train(self,text,epochs=1,lr=0.01):
        if epochs<1 or not math.isfinite(lr) or lr<=0:
            raise ValueError("Invalid training settings")
        tokens=self.model.tokenizer.encode(text)
        if len(tokens)<2:
            raise ValueError("Need at least two tokens")
        for epoch in range(epochs):
            loss=0.
            for i in range(1,len(tokens)):
                logits=self.forward(tokens[max(0,i-self.model.context):i])
                objective=softmax(logits)[tokens[i]].log()*-1
                loss+=objective.x
                objective.backward()
                for p in self.params:
                    p.x-=lr*max(-1.,min(1.,p.grad))
            print(f"adapter epoch {epoch+1}: loss {loss/(len(tokens)-1):.4f}")

    def save(self,path):
        Path(path).write_text(json.dumps({"format":"nexora-output-lora-v1","rank":self.rank,
            "alpha":self.alpha,"hidden":self.model.hidden,"vocab":self.model.chars,
            "a":[[v.x for v in row] for row in self.a],
            "b":[[v.x for v in row] for row in self.b]}),encoding="utf-8")

    @classmethod
    def load(cls,model,path):
        d=json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format")!="nexora-output-lora-v1" or d["hidden"]!=model.hidden or d["vocab"]!=model.chars:
            raise ValueError("Incompatible adapter")
        obj=cls(model,d["rank"],d["alpha"])
        for matrix,values in ((obj.a,d["a"]),(obj.b,d["b"])):
            if len(matrix)!=len(values) or any(len(r)!=len(s) for r,s in zip(matrix,values)):
                raise ValueError("Invalid adapter shape")
            for row,vals in zip(matrix,values):
                for p,v in zip(row,vals):
                    if not isinstance(v,(int,float)) or not math.isfinite(v):
                        raise ValueError("Invalid adapter weight")
                    p.x=v
        return obj

    def merge(self):
        """Apply delta once to the base output weights; discard adapter afterwards."""
        for i,row in enumerate(self.base):
            for j,p in enumerate(row):
                p.x+=self.alpha/self.rank*sum(self.a[i][k].x*self.b[k][j].x for k in range(self.rank))
        return self.model
