import math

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

def matmul(a, b):
    if not a or not b or not b[0]:
        raise ValueError("Empty matrix")
    k, n = len(b), len(b[0])
    if any(len(row) != k for row in a) or any(len(row) != n for row in b):
        raise ValueError("Incompatible matrix shapes")
    columns = list(zip(*b))
    return [[sum(x*y for x,y in zip(row,col)) for col in columns] for row in a]
