import json, math, random
from pathlib import Path
from ..core.tensor import Value, softmax, matmul
from ..layers.normalization import layer_norm
from tokenizer import Tokenizer

class Nexora:
    def __init__(self, chars, hidden=8, context=8, heads=2, layers=1, seed=42):
        if not chars or hidden < 1 or context < 1 or heads < 1 or hidden % heads or layers < 1:
            raise ValueError("Invalid model dimensions; hidden must be divisible by heads.")
        self.chars, self.ids = chars, {c:i for i,c in enumerate(chars)}
        self.tokenizer = Tokenizer(chars)
        self.hidden, self.context, self.heads, self.layers = hidden, context, heads, layers
        self.rng = random.Random(seed)
        self.params = []
        def matrix(rows, cols):
            m = [[Value(self.rng.uniform(-0.2, 0.2)) for _ in range(cols)] for _ in range(rows)]
            self.params.extend(v for row in m for v in row)
            return m
        self.token = matrix(len(chars), hidden)
        self.position = matrix(context, hidden)
        self.blocks = []
        for _ in range(layers):
            self.blocks.append([matrix(hidden, hidden) for _ in range(4)] +
                               [matrix(hidden, 2*hidden), matrix(2*hidden, hidden)])
        self.norms = [(matrix(1, hidden)[0], matrix(1, hidden)[0],
                       matrix(1, hidden)[0], matrix(1, hidden)[0]) for _ in range(layers)]
        for norms in self.norms:
            for j in range(hidden):
                norms[0][j].x = norms[2][j].x = 1.
                norms[1][j].x = norms[3][j].x = 0.
        self.output = matrix(hidden, len(chars))

    @staticmethod
    def linear(x, w):
        return matmul([x], w)[0]

    @staticmethod
    def norm(x, gain, bias):
        return layer_norm(x, gain, bias)

    def forward(self, tokens):
        tokens = tokens[-self.context:]
        x = [[a+b for a,b in zip(self.token[t], self.position[i])] for i,t in enumerate(tokens)]
        d = self.hidden // self.heads
        for block, norms in zip(self.blocks, self.norms):
            wq,wk,wv,wo,w1,w2 = block
            g1,b1,g2,b2 = norms
            normalized = [self.norm(row,g1,b1) for row in x]
            q,k,v = ([self.linear(row,w) for row in normalized] for w in (wq,wk,wv))
            out = []
            for i in range(len(x)):
                joined = []
                for head in range(self.heads):
                    start = head*d
                    scores = [sum(q[i][j]*k[t][j] for j in range(start,start+d))*(1/math.sqrt(d))
                              for t in range(i+1)]
                    weights = softmax(scores)
                    joined.extend(sum(weights[t]*v[t][j] for t in range(i+1))
                                  for j in range(start,start+d))
                att = self.linear(joined, wo)
                residual = [a+b for a,b in zip(x[i], att)]
                ff = self.linear([a.tanh() for a in self.linear(self.norm(residual,g2,b2),w1)], w2)
                out.append([a+b for a,b in zip(residual,ff)])
            x = out
        return self.linear(x[-1], self.output)

    def train(self, text, epochs=1, lr=0.01, batch_size=1):
        if len(text)<2 or epochs<1 or lr<=0 or batch_size<1:
            raise ValueError("Invalid training data or settings.")
        tokens = self.tokenizer.encode(text)
        if len(tokens) < 2:
            raise ValueError('Need at least two tokens')
        m = [0.] * len(self.params)
        v = [0.] * len(self.params)
        step = 0
        for epoch in range(epochs):
            loss = 0.
            for start in range(1, len(tokens), batch_size):
                end = min(start + batch_size, len(tokens))
                grads = [0.] * len(self.params)
                for i in range(start, end):
                    logits = self.forward(tokens[max(0,i-self.context):i])
                    p = softmax(logits)
                    objective = p[tokens[i]].log()*-1
                    loss += objective.x
                    objective.backward()
                    for j, param in enumerate(self.params):
                        grads[j] += param.grad / (end-start)
                step += 1
                for j, param in enumerate(self.params):
                    g = max(-1., min(1., grads[j]))
                    m[j] = 0.9*m[j] + 0.1*g
                    v[j] = 0.999*v[j] + 0.001*g*g
                    param.x -= lr*(m[j]/(1-0.9**step))/(math.sqrt(v[j]/(1-0.999**step))+1e-8)
            print(f"epoch {epoch+1}: loss {loss/(len(tokens)-1):.4f}")

    def generate(self, prompt, length=100, temperature=1.):
        if not prompt or temperature<=0 or length<0:
            raise ValueError("Prompt must use training characters; invalid generation settings.")
        tokens = self.tokenizer.encode(prompt)
        for _ in range(length):
            logits = self.forward(tokens)
            peak = max(v.x for v in logits)
            weights = [math.exp((v.x-peak)/temperature) for v in logits]
            tokens.append(self.rng.choices(range(len(weights)), weights=weights)[0])
        return self.tokenizer.decode(tokens)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(version=4, chars=self.chars, merges=self.tokenizer.merges, hidden=self.hidden,
            context=self.context, heads=self.heads, layers=self.layers,
            weights=[p.x for p in self.params])), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 4:
            raise ValueError("Incompatible checkpoint; retrain with this version.")
        model = cls(data["chars"],data["hidden"],data["context"],data["heads"],data["layers"])
        model.tokenizer = Tokenizer(data['chars'], data['merges'])
        if len(model.params)!=len(data["weights"]):
            raise ValueError("Invalid checkpoint size.")
        for p,w in zip(model.params,data["weights"]):
            p.x = w
        return model

