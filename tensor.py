"""Small rectangular matrix operations for Nexora (standard library only).

Works with numeric scalars and Nexora's differentiable Value scalars.
This is a CPU reference implementation, not a GPU tensor backend.
"""

def matmul(a, b):
    if not a or not b or not b[0]:
        raise ValueError("Empty matrix")
    k, n = len(b), len(b[0])
    if any(len(row) != k for row in a) or any(len(row) != n for row in b):
        raise ValueError("Incompatible matrix shapes")
    columns = list(zip(*b))
    return [[sum(x*y for x,y in zip(row,col)) for col in columns] for row in a]
