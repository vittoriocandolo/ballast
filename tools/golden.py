# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Write the golden renders that tests/test_golden.py compares against (docs/design.md: Reproducibility).

Regenerate them only for a deliberate change to the sound, and say so in the commit.

    uv run python -m tools.golden

Each preset renders at both base rates, and keeps 512 of its float32 samples: the first 128, where the attack lives, and
384 spread evenly over the rest. Across platforms, rounding may move them by far less than the tolerance, a millionth of
full scale; a change to the sound moves them by more.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ballast_synth import patch, render
from ballast_synth.cli import PRESET_DIR, PRESETS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

STORE = Path(__file__).resolve().parent.parent / "tests" / "golden.json"
RATES = (44100, 48000)  # one rate of each family
HEAD, SPREAD = 128, 384  # the samples kept from the start, and spread over the rest
TOLERANCE = 1e-6  # how far a sample may move across platforms, of full scale


def picks(size: int) -> NDArray[np.intp]:
    """Return the indices of the samples kept from a render of `size` samples."""
    return np.concatenate((np.arange(HEAD), np.linspace(HEAD, size - 1, SPREAD).round().astype(np.intp)))


def golden() -> dict[str, NDArray[np.float32]]:
    """Render every preset at both base rates, and keep its samples, by "preset@rate"."""
    out = {}
    for name in PRESETS:
        p = patch.loads(PRESET_DIR.joinpath(f"{name}.toml").read_text(encoding="utf-8"))
        for rate in RATES:
            audio, _ = render.render(patch.edit(p, "output.sample_rate", rate))
            out[f"{name}@{rate}"] = audio[picks(audio.size)]
    return out


def stored() -> dict[str, NDArray[np.float32]]:
    """Read the stored golden renders."""
    raw = json.loads(STORE.read_text(encoding="utf-8"))
    return {key: np.frombuffer(base64.b64decode(text), dtype="<f4") for key, text in raw.items()}


def main(argv: Sequence[str] | None = None) -> int:
    """Render every preset's golden samples and write them over the stored ones."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    now = golden()
    text = {key: base64.b64encode(samples.astype("<f4").tobytes()).decode("ascii") for key, samples in now.items()}
    STORE.write_text(json.dumps(text, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(f"wrote {len(now)} golden renders to {STORE.name}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
