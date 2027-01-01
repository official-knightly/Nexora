"""Nexora from-scratch language model package."""

__version__ = "0.8.0"

from .models.transformer import Nexora
from .core.tensor import Value, softmax
