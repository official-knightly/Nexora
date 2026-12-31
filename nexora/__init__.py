"""Nexora from-scratch language model package."""

__version__ = "0.7.0"

from .models.transformer import Nexora
from .core.tensor import Value, softmax
