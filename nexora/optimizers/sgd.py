class SGD:
    def __init__(self, params, lr=0.01, momentum=0.0):
        self.params = list(params)
        self.lr, self.momentum = lr, momentum
        self.velocity = [0.] * len(self.params)
    def step(self, grads):
        if len(grads) != len(self.params):
            raise ValueError('Gradient size mismatch')
        for i,(p,g) in enumerate(zip(self.params, grads)):
            self.velocity[i] = self.momentum*self.velocity[i] + g
            p.x -= self.lr*self.velocity[i]
