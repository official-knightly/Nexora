"""CPU reference multidimensional tensor autodiff. No third-party dependencies."""
import math
from itertools import product


def indices(shape):
    return product(*(range(n) for n in shape))


def offset(shape, index):
    pos = 0
    for n, i in zip(shape, index):
        pos = pos*n+i
    return pos


def flatten(value):
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("Empty dimensions are not supported")
        parts = [flatten(x) for x in value]
        if any(s != parts[0][0] for s, _ in parts):
            raise ValueError("Ragged tensor")
        return (len(value),)+parts[0][0], [v for _, vs in parts for v in vs]
    return (), [float(value)]


class Tensor:
    """Dense row-major tensor. Gradients accumulate until zero_grad()."""
    def __init__(self, value, requires_grad=False):
        self.shape, self.data = flatten(value)
        self.requires_grad = requires_grad
        self.grad = [0.] * len(self.data)
        self.parents = ()

    @classmethod
    def _make(cls, shape, data, parents=()):
        obj = cls.__new__(cls)
        obj.shape, obj.data = tuple(shape), list(data)
        obj.requires_grad = any(p.requires_grad for p, _ in parents)
        obj.grad = [0.] * len(obj.data)
        obj.parents = tuple(parents)
        return obj

    def zero_grad(self):
        self.grad[:] = [0.] * len(self.data)

    def item(self):
        if self.shape != ():
            raise ValueError("Expected scalar")
        return self.data[0]

    def reshape(self, *shape):
        if any(type(n) is not int or n < 1 for n in shape) or math.prod(shape)!=len(self.data):
            raise ValueError("Invalid reshape")
        return Tensor._make(shape, self.data, ((self, lambda g: g),))

    def _binary(self, other, multiply):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        if self.shape != other.shape and self.shape != () and other.shape != ():
            raise ValueError("Shapes must match or be scalar")
        shape = self.shape if self.shape else other.shape
        n = math.prod(shape)
        ai = [0 if not self.shape else i for i in range(n)]
        bi = [0 if not other.shape else i for i in range(n)]
        data = [self.data[a]*other.data[b] if multiply else self.data[a]+other.data[b] for a,b in zip(ai,bi)]
        def back_a(g):
            out=[0.]*len(self.data)
            for i,(a,b) in enumerate(zip(ai,bi)):
                out[a]+=g[i]*(other.data[b] if multiply else 1.)
            return out
        def back_b(g):
            out=[0.]*len(other.data)
            for i,(a,b) in enumerate(zip(ai,bi)):
                out[b]+=g[i]*(self.data[a] if multiply else 1.)
            return out
        return Tensor._make(shape,data,((self,back_a),(other,back_b)))

    def __add__(self, other):
        return self._binary(other,False)
    __radd__=__add__

    def __mul__(self, other):
        return self._binary(other,True)
    __rmul__=__mul__

    def __sub__(self, other):
        return self+other*(-1.)

    def sum(self):
        return Tensor._make((),[sum(self.data)],((self,lambda g:[g[0]]*len(self.data)),))

    def mean(self):
        return self.sum()*(1./len(self.data))

    def _unary(self, fn, derivative):
        data=[fn(x) for x in self.data]
        slopes=[derivative(x,y) for x,y in zip(self.data,data)]
        return Tensor._make(self.shape,data,((self,lambda g:[a*b for a,b in zip(g,slopes)]),))

    def tanh(self):
        return self._unary(math.tanh,lambda x,y:1-y*y)

    def exp(self):
        return self._unary(math.exp,lambda x,y:y)

    def log(self):
        return self._unary(math.log,lambda x,y:1/x)

    def __matmul__(self, other):
        if not isinstance(other,Tensor) or len(self.shape)!=2 or len(other.shape)!=2:
            raise ValueError("matmul requires two matrices")
        m,k=self.shape
        k2,n=other.shape
        if k!=k2:
            raise ValueError("Incompatible matrix shapes")
        a,b=self.data,other.data
        out=[sum(a[i*k+t]*b[t*n+j] for t in range(k)) for i in range(m) for j in range(n)]
        def ba(g):
            return [sum(g[i*n+j]*b[t*n+j] for j in range(n)) for i in range(m) for t in range(k)]
        def bb(g):
            return [sum(a[i*k+t]*g[i*n+j] for i in range(m)) for t in range(k) for j in range(n)]
        return Tensor._make((m,n),out,((self,ba),(other,bb)))

    def backward(self, gradient=None):
        if gradient is None:
            if self.shape != ():
                raise ValueError("Non-scalar output needs explicit flat gradient")
            gradient=[1.]
        if len(gradient)!=len(self.data):
            raise ValueError("Gradient shape mismatch")
        order=[]; seen=set(); stack=[(self,False)]
        while stack:
            node,visited=stack.pop()
            if visited:
                order.append(node)
            elif node not in seen:
                seen.add(node); stack.append((node,True))
                stack.extend((p,False) for p,_ in node.parents if p.requires_grad)
        # Use fresh per-call adjoints, then accumulate into public gradients.
        adj={self:list(gradient)}
        for node in reversed(order):
            g=adj.get(node,[0.]*len(node.data))
            if node.requires_grad:
                node.grad[:]=[a+b for a,b in zip(node.grad,g)]
            for p,fn in node.parents:
                if p.requires_grad:
                    pg=fn(g)
                    adj[p]=[a+b for a,b in zip(adj.get(p,[0.]*len(pg)),pg)]
