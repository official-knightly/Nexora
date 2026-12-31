import math
class Adam:
    def __init__(self, params, lr=0.001, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.weight_decay = lr, weight_decay
        self.m = [0.] * len(self.params)
        self.v = [0.] * len(self.params)
        self.t = 0
    def step(self, grads):
        if len(grads) != len(self.params):
            raise ValueError('Gradient size mismatch')
        self.t += 1
        for i, (p,g) in enumerate(zip(self.params, grads)):
            self.m[i] = .9*self.m[i] + .1*g
            self.v[i] = .999*self.v[i] + .001*g*g
            p.x *= 1-self.lr*self.weight_decay
            p.x -= self.lr*(self.m[i]/(1-.9**self.t))/(math.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
class AdamW(Adam):
    def __init__(self, params, lr=0.001, weight_decay=0.01):
        super().__init__(params, lr, weight_decay)
