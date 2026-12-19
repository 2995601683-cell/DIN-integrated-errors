"""Normalize a sin²-windowed sinusoid on the whole horizon."""
import math


def carrier_energy(cycles):
    """Integral of sin^4(pi*u) sin^2(2*pi*cycles*u) on [0,1]."""
    if not isinstance(cycles, int) or cycles < 1:
        raise ValueError('cycles must be a positive integer')
    return 5/32 if cycles == 1 else 3/16


def line_amplitude(cycles, horizon, budget):
    if not (math.isfinite(horizon) and horizon > 0 and math.isfinite(budget) and budget >= 0):
        raise ValueError('Invalid horizon or norm budget')
    return budget / math.sqrt(horizon*carrier_energy(cycles))
