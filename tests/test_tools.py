# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""The tools that write the shipped and the recorded data: they compare filters by what they do, and refuse a typo."""

import numpy as np
import pytest

from ballast_synth import family
from tools import design_decimator

BAD_USAGE = 2  # the exit status for arguments a tool does not know


def test_a_fresh_decimator_is_compared_by_its_response() -> None:
    """Take taps moved by rounding for the same filter, and refuse a changed response or another length."""
    base = 48000
    taps = family.decimator(base)
    nudged = taps + 1e-13 * np.random.default_rng(1).normal(size=taps.size)
    assert design_decimator.same(nudged, taps, base)
    assert not design_decimator.same(taps * 1.001, taps, base)
    assert not design_decimator.same(taps[:-1], taps, base)


def test_an_unknown_option_is_refused_before_anything_is_written() -> None:
    """Refuse an unknown option, where to go on would replace the shipped data."""
    with pytest.raises(SystemExit) as refused:
        design_decimator.main(["--unknown"])
    assert refused.value.code == BAD_USAGE
