"""Continuous phase search on the periodic complex DAC waveform."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft
from scipy.optimize import minimize

SEARCH_GRID = 4
VERIFY_GRID = 8
# A progressively sharper smooth maximum keeps the total FFT budget bounded.
_STAGES = ((2.5, 20), (8.0, 16), (24.0, 12))


def _wave(bins, coefficients, size, *, dtype=np.complex128):
    spectrum = np.zeros(size, dtype=dtype)
    spectrum[bins] = coefficients
    samples = ifft(spectrum, overwrite_x=True)
    samples *= size
    return samples


def _objective(theta, beta, bins, amplitude, size):
    """Return smooth maximum power, phase gradient and actual peak power."""
    coefficients = amplitude * np.exp(1j * theta)
    # Use smaller FFT buffers during optimization only. The acceptance check
    # below recomputes both waveforms from the double-precision coefficients.
    samples = _wave(bins, coefficients, size, dtype=np.complex64)
    power = samples.real**2 + samples.imag**2
    peak = float(power.max())
    # Exclude weights below exp(-25) relative to the peak. Accumulate the
    # remaining weights in double precision, including tied maxima.
    active = power > peak - 25 / beta
    weights = np.exp(beta * (power[active].astype(float) - peak))
    total = weights.sum()
    weighted = np.zeros_like(samples)
    weighted[active] = samples[active] * (weights / total)
    gradient = 2 * (coefficients.conj() * fft(weighted, overwrite_x=True)[bins]).imag
    return float(peak + np.log(total) / beta), gradient, float(peak)


def _refine(bins, amplitude, theta, period):
    best = np.inf
    chosen = theta.copy()
    # Equal phases are stationary at a maximally coherent peak. Break this
    # symmetry deterministically. The unmodified input stays eligible.
    if np.ptp(chosen) == 0:
        chosen += 0.2 * np.cos(np.arange(len(chosen)))

    def evaluate(phases, beta):
        nonlocal best, chosen
        value, gradient, peak = _objective(
            phases, beta, bins, amplitude, SEARCH_GRID * period
        )
        if peak < best:
            best = peak
            chosen = phases.copy()
        return value, gradient

    for beta, iterations in _STAGES:
        minimize(
            evaluate,
            chosen,
            args=(beta,),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": iterations, "maxls": 8},
        )
    return chosen % (2 * np.pi)


def guarded_search(bins, amplitude, initial, candidate, lut_size):
    """Refine the sampled winner and verify against the original on a denser grid.

    Inputs are unique, active, even DAC bins in controller order, unit-norm
    amplitudes and two corresponding phase vectors. Return the winning vector,
    its source and the initial and final interpolated peak power ratios.
    """
    period = lut_size // 2
    # Even bins repeat after half the DAC buffer. Sign extension is essential
    # before zero padding, particularly for frequencies below the LO.
    signed = np.where(bins < period, bins, bins - lut_size) // 2

    def verify(theta):
        wave = _wave(signed, amplitude * np.exp(1j * theta), VERIFY_GRID * period)
        return float(np.abs(wave[::VERIFY_GRID]).max() ** 2), float(
            np.abs(wave).max() ** 2
        )

    first, ceiling = verify(initial)
    best = ceiling
    selected, source = initial, "initial"
    if len(bins) > 1:
        refined = _refine(signed, amplitude, candidate, period)
        for tag, theta in (("random", candidate), ("continuous", refined)):
            if np.array_equal(initial, theta):
                continue
            peak, checked = verify(theta)
            if peak <= first and checked < best:
                selected, source, best = theta, tag, checked
    return selected, source, ceiling, best
