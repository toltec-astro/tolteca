"""Continuous phase search on the periodic complex DAC waveform."""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, ifft
from scipy.optimize import minimize

SEARCH_GRID = 4
VERIFY_GRID = 8
# A progressively sharper smooth maximum keeps the total FFT budget bounded.
_STAGES = ((2.5, 23), (8.0, 22), (24.0, 18))


def _wave(bins, coefficients, size):
    spectrum = np.zeros(size, complex)
    spectrum[bins] = coefficients
    samples = ifft(spectrum, overwrite_x=True)
    samples *= size
    return samples


def _objective(theta, beta, bins, amplitude, size):
    """Return smooth maximum power, phase gradient and actual peak power."""
    coefficients = amplitude * np.exp(1j * theta)
    samples = _wave(bins, coefficients, size)
    power = samples.real**2 + samples.imag**2
    peak = power.max()
    # Underflow in the negligible tail is harmless.
    with np.errstate(under="ignore"):
        weights = np.exp(beta * (power - peak))
    total = weights.sum()
    samples *= weights / total
    gradient = 2 * (coefficients.conj() * fft(samples, overwrite_x=True)[bins]).imag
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
            options={"maxiter": iterations, "maxls": 10},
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
