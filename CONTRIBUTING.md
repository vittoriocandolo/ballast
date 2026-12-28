# Contributing

Thank you for helping with Ballast.

Report a bug or propose an idea in the [issues](https://github.com/vittoriocandolo/ballast/issues/new/choose), where a
form asks for what is needed, and ask a question in the
[discussions](https://github.com/vittoriocandolo/ballast/discussions). Report a vulnerability privately, as
[SECURITY.md](SECURITY.md) explains.

## Set up

Ballast uses [uv](https://docs.astral.sh/uv/):

```
uv sync --all-extras
```

## Check a change

```
uv run coverage run -m pytest
uv run coverage report
uv run ruff check
uv run ruff format --check
uv run mypy
uv run typos
git ls-files -z '*.md' | xargs -0 uv run mdformat --check
uv run zizmor --persona auditor .
```

Coverage runs the tests and requires every line and every branch of `ballast_synth` to run, ruff runs every stable rule,
mypy checks all the code strictly, as Python 3.12 would run it, pytest turns any warning into an error, typos checks the
spelling of code and documentation, in British English with -ize (Oxford spelling: the -ize words in use are listed with
typos's settings in `pyproject.toml`), mdformat checks that the Markdown is formatted, wrapped at 120 as the code is,
and zizmor audits the GitHub workflows. `uv run pytest` alone runs the tests faster.
`git ls-files -z '*.md' | xargs -0 uv run mdformat` formats the Markdown.

`uv run ruff check --fix`, then `uv run ruff format`, fix most of what ruff finds; in that order, the formatter keeps
the trailing commas the linter adds. The formatter warns that the trailing comma rule, COM812, may conflict with it: on
this code they agree, so the rule stays on.

CI runs mypy and the tests on every platform and Python that Ballast supports, and the tests again with the oldest
supported NumPy and SciPy.

CI also fuzzes the patch reader and the WAV reader with [Atheris](https://github.com/google/atheris), two minutes each,
from the presets and a file of every sample format: any input must be read or refused with the reason, and a patch read
must come back unchanged from its canonical text. To fuzz locally, on Linux on x86-64 where Atheris has wheels:

```
uv run --group fuzz python fuzz/patch.py -max_total_time=120
uv run --group fuzz python fuzz/wav.py -max_total_time=120
```

## Rules

- **Correct, simple, minimal, elegant, in that order.** A change that makes the code shorter but less obviously correct
  is not an improvement.
- **Renders stay bit for bit the same.** On one platform with the same NumPy and SciPy, a change to any rendered sample
  changes the sound of existing patches. It needs a reason, a changelog entry, a new version and new references
  (`uv run python -m tools.references --force`). Across platforms and library versions, samples may differ by rounding,
  which is no change: the references allow a millionth of full scale.
- **Patches have no defaults.** A new field means a new schema version, and older schemas keep rendering exactly as
  before.
- **Seeds and names are forever.** The keys that seed the noise, the dither, the room, the variations and the repeats,
  `ballast/noise/v1`, `ballast/dither/v1`, `ballast/room/v1`, `ballast/vary/v1` and `ballast/play/v1`, and the WAV chunk
  `blst` never change: a new behaviour takes a new key.
- **Every behaviour has a test,** written as a property that holds on every platform, such as "rendering in blocks never
  changes a sample", rather than as a stored hash of a render, which rounding would break. The one stored reference,
  samples of every preset, allows for rounding. Coverage checks that the tests run every line and every branch; code no
  test can reach is removed, not excluded.
- **Errors say where and what.** They name the file or the field path, and the problem.
- **NumPy and SciPy are the only dependencies,** and `sounddevice` only for audition.
- **Every check stays on.** Fix what a linter finds instead of silencing it. The one exception is `assert` in tests,
  which is how pytest checks.

## Documentation

The figures in `docs/figures`, the sounds in `docs/audio` and the preset gallery `docs/presets.md` are generated from
the code:

```
uv run python -m docs.build          # write them
uv run python -m docs.build --check  # list what is out of date, and fail if any is
```

CI runs the check. Commit them with the change that alters them, and keep the documentation in `docs/` and the README
true to the code. The tests check that every link in the documentation leads somewhere, that every figure and sound is
shown, and that the patch reference's example is the tight preset as it ships. On PyPI the README's links point into the
repository at the release's tag (`hatch_build.py`).

## Frozen filters

The decimators ship as data in `src/ballast_synth/data`, checked by SHA-256.
`uv run python -m tools.design_decimator --check` designs them again with the current NumPy and SciPy and checks that
each design is the shipped filter: the same length, and the same passband and stopband to 10⁻⁴ dB. The taps themselves
differ by about 10⁻¹¹ between library versions, since the minimum-phase method takes the logarithm of a spectrum 116 dB
down; the shipped data, not a fresh design, is what renders use. Without `--check` it replaces the shipped data, which
changes every render.

## Releasing

1. Set the version in `pyproject.toml` and `src/ballast_synth/__init__.py`; a test checks that they agree.
2. Move the changelog's entries under the new version, with the date.
3. Tag the commit `vX.Y.Z` and push the tag.

The release workflow then checks that the tag matches the version, runs the tests, builds the package and publishes it
to PyPI as `ballast-synth`, through PyPI's trusted publishing: configure this repository and its `pypi` environment as a
trusted publisher on PyPI once, and no token is needed. The tests and the build run in a job that never holds the
publishing token; a second job, which runs no project code, uploads what the first built, with attestations of where it
was built. Give the `pypi` environment required reviewers, so that a pushed tag publishes only once someone approves it.
The package is `ballast_synth`; the command stays `ballast`.

## Commits and pull requests

Write commit subjects in the imperative, such as "Add a 24-bit export", with a body that explains why. Keep a pull
request to one change, with its tests and documentation.

## Licence

Ballast is licensed under the GNU GPL version 3 or later, with the additional permission in [NOTICE](NOTICE) for the
files it writes. By contributing, you agree to license your contribution under the same terms, so that the sounds people
make with Ballast stay theirs.
