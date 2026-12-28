# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Design the frozen decimators (docs/design.md: Rates and the decimator) and write them to src/ballast_synth/data.

The renderer never designs filters: it loads these coefficients and checks their SHA-256, which family.py holds. Run
this only to change the filters, which changes every render.

    uv run python -m tools.design_decimator            # write the shipped designs
    uv run python -m tools.design_decimator --check    # compare a fresh design with the shipped data

The homomorphic method takes the logarithm of a spectrum that reaches 116 dB down, so the rounding of its FFTs, which
differs between library versions, moves the taps by about 10⁻¹¹: a fresh design is the same filter,
not the same bits. The check compares what a filter is: its length, and its passband and stopband to 10⁻⁴ dB.

Design: a Kaiser-window linear-phase prototype at 117 dB, converted to minimum phase by SciPy's full-length homomorphic
method with a 2^21-point FFT, then scaled so that the taps sum to exactly 1.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import firwin, kaiserord, minimum_phase

from ballast_synth import family

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

DATA = Path(__file__).resolve().parent.parent / "src" / "ballast_synth" / "data"
PASSBAND_HZ = 20000.0
PROTOTYPE_DB = 117.0  # the linear-phase prototype's attenuation; the minimum-phase filter keeps more than 116 dB
N_FFT = 1 << 21  # the homomorphic method's FFT length: a shorter one leaves more ripple in the passband
RIPPLE_DB = 0.001  # the specification: the passband flat within ±0.001 dB,
STOPBAND_DB = 110.0  # and everything from half the base rate up at least 110 dB down
SPEC_DB = 1e-4  # how close a fresh design's passband and stopband must come to the shipped one's


def design(base: int) -> NDArray[np.float64]:
    """Design the minimum-phase decimator of a family, with taps that sum to exactly 1."""
    rate = base * family.OVERSAMPLING
    numtaps, beta = kaiserord(PROTOTYPE_DB, (base / 2 - PASSBAND_HZ) / (rate / 2))
    prototype = firwin(numtaps | 1, (PASSBAND_HZ + base / 2) / 2, window=("kaiser", beta), fs=rate)
    taps: NDArray[np.float64] = minimum_phase(prototype, method="homomorphic", n_fft=N_FFT, half=False)
    taps = taps / math.fsum(taps)
    taps[np.argmax(taps)] += 1.0 - math.fsum(taps)  # whatever rounding left over, on the largest tap
    if math.fsum(taps) != 1.0:
        msg = f"the {base} Hz family's taps do not sum to exactly 1"
        raise RuntimeError(msg)
    return taps


def measure(taps: NDArray[np.float64], base: int) -> tuple[float, float, float]:
    """Measure the passband ripple and the stopband attenuation in dB, and the ms that hold 99% of the energy."""
    n = 1 << 22
    f = np.fft.rfftfreq(n, 1 / (base * family.OVERSAMPLING))
    db = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(taps, n)), 1e-300))
    energy = np.cumsum(taps * taps) / np.sum(taps * taps)
    energy99_ms = (np.searchsorted(energy, 0.99) + 1) * 1000 / (base * family.OVERSAMPLING)
    return float(np.max(np.abs(db[f <= PASSBAND_HZ]))), float(-np.max(db[f >= base / 2])), float(energy99_ms)


def same(fresh: NDArray[np.float64], shipped: NDArray[np.float64], base: int) -> bool:
    """Return whether two designs are the same filter: the same length, passband and stopband."""
    if fresh.size != shipped.size:
        return False
    (ripple, stopband, _), (ripple_0, stopband_0, _) = measure(fresh, base), measure(shipped, base)
    return max(abs(ripple - ripple_0), abs(stopband - stopband_0)) <= SPEC_DB


def main(argv: Sequence[str] | None = None) -> int:
    """Design both families' decimators, and write them, or with --check compare them with the shipped ones."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare a fresh design with the shipped data")
    args = ap.parse_args(argv)
    status = 0
    for base in sorted(set(family.FAMILY.values())):
        taps = design(base)
        ripple, stopband, energy99_ms = measure(taps, base)
        if ripple > RIPPLE_DB or stopband < STOPBAND_DB:
            msg = f"the {base} Hz family misses its specification: ±{ripple} dB, {stopband} dB"
            raise SystemExit(msg)
        raw = taps.astype("<f8").tobytes()
        path = DATA / f"decimator-{base}x{family.OVERSAMPLING}.f64"
        if not args.check:
            path.write_bytes(raw)
            verdict = "written"
        elif same(taps, np.fromfile(path, dtype="<f8"), base):
            verdict = "the shipped filter"
        else:
            verdict = "NOT the shipped filter"
            status = 1
        sys.stdout.write(
            f"{path.name}: {taps.size} taps, ±{ripple:.7f} dB to 20 kHz, {stopband:.2f} dB down from {base / 2:g} Hz,"
            f" 99% of the energy in {energy99_ms:.3f} ms, sha256 {hashlib.sha256(raw).hexdigest()}; {verdict}\n",
        )
    return status


if __name__ == "__main__":
    sys.exit(main())
