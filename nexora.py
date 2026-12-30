"""Nexora: a tiny scratch-built causal character transformer (stdlib only)."""
import argparse
import json
import math
import random
from pathlib import Path
from tokenizer import Tokenizer
from tensor import matmul


class Value:
    def __init__(self, x, parents=()):
        self.x, self.grad, self.parents = float(x), 0.0, parents

    def __add__(self, other):
        b = val(other)
        return Value(self.x+b.x, ((self, 1.), (b, 1.)))

    __radd__ = __add__

    def __mul__(self, other):
        b = val(other)
        return Value(self.x*b.x, ((self, b.x), (b, self.x)))

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + val(other)*-1

    def __rsub__(self, other):
        return val(other) + self*-1

    def exp(self):
        y = math.exp(self.x)
        return Value(y, ((self, y),))

    def log(self):
        return Value(math.log(self.x), ((self, 1/self.x),))

    def rsqrt(self):
        y = self.x ** -0.5
        return Value(y, ((self, -0.5 * self.x ** -1.5),))

    def tanh(self):
        y = math.tanh(self.x)
        return Value(y, ((self, 1-y*y),))

    def backward(self):
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, visited = stack.pop()
            if visited:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((p, False) for p, _ in node.parents)
        for node in order:
            node.grad = 0.
        self.grad = 1.
        for node in reversed(order):
            for p, weight in node.parents:
                p.grad += node.grad*weight


def val(x):
    return x if isinstance(x, Value) else Value(x)


def softmax(xs):
    peak = max(x.x for x in xs)
    exps = [(x-peak).exp() for x in xs]
    total = sum(x.x for x in exps)
    # Differentiable reciprocal of sum.
    s = sum(exps)
    inv = Value(1/total, ((s, -1/(total*total)),))
    return [x*inv for x in exps]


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
        mean = sum(x) * (1 / len(x))
        centered = [v-mean for v in x]
        variance = sum(v*v for v in centered) * (1 / len(x))
        scale = (variance + 1e-5).rsqrt()
        return [v*scale*g+b for v,g,b in zip(centered,gain,bias)]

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


def main():
    parser = argparse.ArgumentParser(description="Nexora scratch transformer")
    sub = parser.add_subparsers(dest="command",required=True)
    train = sub.add_parser("train")
    train.add_argument("text")
    train.add_argument("--vocab-size",type=int,default=256)
    train.add_argument("--batch-size",type=int,default=1)
    train.add_argument("--epochs",type=int,default=1)
    train.add_argument("--hidden",type=int,default=8)
    train.add_argument("--context",type=int,default=8)
    train.add_argument("--heads",type=int,default=2)
    train.add_argument("--layers",type=int,default=1)
    train.add_argument("--lr",type=float,default=0.01)
    gen = sub.add_parser("generate")
    gen.add_argument("prompt")
    gen.add_argument("--length",type=int,default=100)
    gen.add_argument("--temperature",type=float,default=1.)
    for p in (train,gen):
        p.add_argument("--checkpoint",default="nexora.json")
    args = parser.parse_args()
    try:
        if args.command=="train":
            text = Path(args.text).read_text(encoding="utf-8")
            tokenizer = Tokenizer.train(text, args.vocab_size)
            model = Nexora(tokenizer.vocab,args.hidden,args.context,args.heads,args.layers)
            model.tokenizer = tokenizer
            model.train(text,args.epochs,args.lr,args.batch_size)
            model.save(args.checkpoint)
        else:
            print(Nexora.load(args.checkpoint).generate(args.prompt,args.length,args.temperature))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
