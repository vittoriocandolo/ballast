# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""Variations: drawn from a seed, the same in every version, always valid, near the patch they vary."""

import math

import pytest

from ballast_synth import patch, vary
from ballast_synth.cli import PRESETS

from .conftest import preset_text

TONE_TOP_HZ = 6666.0  # the highest whole hertz whose triple stays within 20 kHz
BODY_TOP = 666.666  # the highest ratio, to 3 decimals, that keeps a 30 Hz body within 20 kHz


def test_the_draws_never_change() -> None:
    """Draw the moves of seed 1, variation 1, as every version of Ballast must."""
    assert vary.draws(1, 1) == {
        "drop": -0.3565903717224823,
        "speed": -0.923924873105054,
        "length": 0.5429777761580306,
        "click": 0.8699582567616528,
        "tone": -0.2944284380396489,
        "drive": 0.3964504150628425,
        "bright": 0.31754644019652867,
    }


def test_each_seed_and_number_draws_its_own_moves() -> None:
    """Draw for two seeds and two numbers: four different sets, every draw in [-1, 1)."""
    sets = [vary.draws(seed, number) for seed in (1, 2) for number in (1, 2)]
    assert len({tuple(d.values()) for d in sets}) == len(sets)
    assert all(-1.0 <= u < 1.0 for d in sets for u in d.values())


@pytest.mark.parametrize("name", PRESETS)
def test_variations_are_valid_and_keep_the_tuning_and_levels(name: str) -> None:
    """Vary every preset 20 times: valid patches, each the same for the same seed, within their moves' reach."""
    p = patch.loads(preset_text(name))
    for number in range(1, 21):
        q, moves = vary.vary(p, 5, number)
        assert patch.loads(patch.dumps(q)) == q
        assert vary.vary(p, 5, number)[0] == q
        assert (q.body.tune_hz, q.body.level_db, q.sub, q.transient, q.output) == (
            p.body.tune_hz,
            p.body.level_db,
            p.sub,
            p.transient,
            p.output,
        )
        reach = 2.0**vary.DROP + 0.001  # and rounding to 3 decimals
        assert 1 / reach <= q.body.pitch[0][1] / p.body.pitch[0][1] <= reach
        assert abs(q.drive.db - p.drive.db) <= vary.DRIVE_DB
        assert len(moves) == 6 + (p.body.bright_hz != 0.0)


def test_variations_round_inside_every_limit() -> None:
    """Vary a tone and a body held near 20 kHz, whose limits, rounded, would land just past it: they step back.

    The tone under a curve from 3 tops out at 20000 / 3 Hz, which rounds up to 6667 Hz; the body in 30 Hz at 20000 / 30,
    which rounds up to a ratio of 666.667.
    """
    p = patch.loads(preset_text("house"))
    p = patch.edit(patch.edit(p, "attack.pitch", ((0.0, 3.0), (5.0, 1.0))), "attack.tone_hz", 6000.0)
    p = patch.edit(patch.edit(p, "body.tune_hz", 30.0), "body.pitch", ((0.0, 666.666), (10.0, 1.0)))
    made = [vary.vary(p, 1, i)[0] for i in range(1, 9)]
    assert max(q.attack.tone_hz for q in made) == TONE_TOP_HZ
    assert max(q.body.pitch[0][1] for q in made) == BODY_TOP


def test_a_silent_click_stays_silent(tight: patch.Patch) -> None:
    """Vary a patch whose attack is off, which keeps it off and says nothing of the click."""
    q, moves = vary.vary(patch.edit(tight, "attack.level_db", -math.inf), 1, 1)
    assert q.attack.level_db == -math.inf
    assert not any(move.startswith("click") for move in moves)


def test_a_grid_makes_every_combination_first_axis_outermost(tight: patch.Patch) -> None:
    """Set the drive at two values and stretch the body twice: four patches, in order, each exactly so."""
    made = vary.grid(tight, [("drive.db", ["6", "12.5"]), ("body.amp", ["x1", "x2"])])
    assert [moves for _, moves in made] == [
        ["drive.db 6", "body.amp x1"],
        ["drive.db 6", "body.amp x2"],
        ["drive.db 12.5", "body.amp x1"],
        ["drive.db 12.5", "body.amp x2"],
    ]
    assert [q.drive.db for q, _ in made] == [6.0, 6.0, 12.5, 12.5]
    assert made[1][0].body.amp == patch.stretch(tight, "body.amp", 2.0).body.amp


def test_a_grid_step_multiplies_numbers_and_sets_choices_and_integers(tight: patch.Patch) -> None:
    """Multiply the tuning, set the phase reference by name, and the polarity as a whole number."""
    q = vary.step(vary.step(vary.step(tight, "body.tune_hz", "x2"), "body.phase_ref", "tail"), "output.polarity", "-1")
    assert (q.body.tune_hz, q.body.phase_ref, q.output.polarity) == (110.0, "tail", -1)


def test_a_grid_reports_every_invalid_combination_and_unknown_field(tight: patch.Patch) -> None:
    """Refuse a field that does not exist, once, and every combination with a value out of range."""
    with pytest.raises(patch.PatchError) as caught:
        vary.grid(tight, [("body.nope", ["1"]), ("drive.db", ["6"])])
    assert caught.value.problems == ["body.nope: no such field"]
    with pytest.raises(patch.PatchError) as caught:
        vary.grid(tight, [("drive.db", ["6", "60"]), ("body.h2", ["0.1", "0.9"])])
    assert caught.value.problems == [
        "drive.db 6, body.h2 0.9: body.h2: 0.9 is outside 0 … 0.5",
        "drive.db 60, body.h2 0.1: drive.db: 60 is outside 0 … 48",
        "drive.db 60, body.h2 0.9: drive.db: 60 is outside 0 … 48",
    ]
    with pytest.raises(patch.PatchError) as caught:
        vary.grid(tight, [("body.amp", ["x1", "x0", "x-1", "xnan"])])
    assert caught.value.problems == [
        f"body.amp {step}: the factor must be a positive number" for step in ("x0", "x-1", "xnan")
    ]
    with pytest.raises(patch.PatchError, match="only a number or a curve can be multiplied"):
        vary.step(tight, "body.phase_ref", "x2")
    with pytest.raises(patch.PatchError, match=r"body\.nope: no such field"):
        vary.step(tight, "body.nope", "1")
    with pytest.raises(patch.PatchError, match=r"drive\.db: 'xfast' is not a factor such as x1\.5"):
        vary.step(tight, "drive.db", "xfast")


@pytest.mark.parametrize(
    ("path", "value", "spread"),
    [
        ("attack.level_db", -26.0, 0.6),  # the softest hit's click near -60 dB
        ("attack.level_db", 21.0, 1.0),  # the hardest hit's near 24 dB
        ("body.amp", 7500.0, 1.0),  # the hardest hit's body near its longest
    ],
)
def test_every_move_keeps_within_every_hit_play_makes(path: str, value: float, spread: float) -> None:
    """Vary a kit held near a limit its softest or hardest hit reaches before the patch does: every variation a patch.

    Each move stays within what the patch allows, the hits its [play] strikes included, as `edit` checks them.
    """
    kit = patch.edit(patch.loads(preset_text("kit")), "play.spread", spread)
    held = patch.stretch(kit, path, value / kit.body.amp[-1][0]) if path == "body.amp" else patch.edit(kit, path, value)
    for number in range(1, 400):
        q, _ = vary.vary(held, 1, number)
        assert patch.loads(patch.dumps(q)) == q


def test_a_kit_far_from_every_limit_varies_as_before() -> None:
    """Vary the kit preset as shipped, far from every limit: each move goes as far as its draw takes it."""
    p = patch.loads(preset_text("kit"))
    for number in range(1, 50):
        q, _ = vary.vary(p, 1, number)
        want = round(min(max(p.attack.level_db + vary.CLICK_DB * vary.draws(1, number)["click"], -60.0), 24.0), 1)
        assert q.attack.level_db == want
