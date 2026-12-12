"""Tiny SCOT-inspired inventory placement optimization on real M5 data."""
from .placement import allocate_equal, allocate_marginal, allocate_proportional, simulate

__all__ = ["allocate_equal", "allocate_marginal", "allocate_proportional", "simulate"]
