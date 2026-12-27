# Copyright (C) 2026 Vittorio Candolo
# SPDX-License-Identifier: GPL-3.0-or-later

"""The documentation's links lead somewhere, every figure and sound in docs/ is shown, and its example is real."""

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

from hatch_build import ReadmeHook
from tools import readme

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md")])
LINK = re.compile(r"\]\(([^)\s]+)\)")  # the target of a Markdown link or image


@pytest.fixture
def read_pyproject() -> dict[str, Any]:
    """Return the project's pyproject.toml, parsed."""
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def prose(page: Path) -> str:
    """Read a page without its code blocks, where brackets and hashes are neither links nor headings."""
    return re.sub(r"^```.*?^```", "", page.read_text(encoding="utf-8"), flags=re.MULTILINE | re.DOTALL)


def anchors(page: Path) -> set[str]:
    """Return the anchors that GitHub gives a page's headings."""
    headings = re.findall(r"^#+ (.+)$", prose(page), flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.strip()).lower().replace(" ", "-") for heading in headings}


def targets(page: Path) -> list[str]:
    """List the targets of a page's links and images, other than web addresses."""
    return [target for target in LINK.findall(prose(page)) if not re.match(r"[a-z]+:", target)]


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_every_link_leads_somewhere(page: Path) -> None:
    """Find the file of every local link, and the heading of every anchor."""
    for target in targets(page):
        path, _, anchor = target.partition("#")
        linked = (page.parent / path).resolve() if path else page
        assert linked.is_file(), f"{target}: no such file"
        if anchor and linked.suffix == ".md":
            assert anchor in anchors(linked), f"{target}: no such heading"


def test_every_figure_and_sound_is_shown() -> None:
    """Find a link to every file in docs/figures and docs/audio, so that none is left behind."""
    linked = {(page.parent / target.partition("#")[0]).resolve() for page in PAGES for target in targets(page)}
    files = {file.resolve() for folder in ("figures", "audio") for file in (ROOT / "docs" / folder).iterdir()}
    assert files <= linked, sorted(file.name for file in files - linked)


def test_the_patch_reference_shows_the_tight_preset_as_it_ships(tight_text: str) -> None:
    """Find the patch reference's first example the very text of the tight preset, which it says it is."""
    page = (ROOT / "docs" / "patch.md").read_text(encoding="utf-8")
    start = page.index("```toml\n") + len("```toml\n")
    assert page[start : page.index("```", start)] == tight_text


def test_the_readme_on_pypi_links_into_the_repository_at_the_release(read_pyproject: dict[str, Any]) -> None:
    """Fill the package's readme as the build does, and find its links absolute, at the tag, each to a file there is."""
    project = read_pyproject["project"]
    metadata: dict[str, Any] = {"urls": project["urls"], "version": project["version"]}
    ReadmeHook(str(ROOT), {}).update(metadata)
    assert metadata["readme"]["content-type"] == "text/markdown"
    repository, tag = project["urls"]["Repository"], f"v{project['version']}"
    page = f"{repository}/blob/{tag}/"
    raw = f"{repository.replace('https://github.com/', 'https://raw.githubusercontent.com/')}/{tag}/"
    found = LINK.findall(metadata["readme"]["text"])
    assert all(t.startswith(("https://", "#")) for t in found)
    pages = [t.removeprefix(page).partition("#")[0] for t in found if t.startswith(page)]
    media = [t.removeprefix(raw) for t in found if t.startswith(raw)]
    assert "docs/guide.md" in pages
    assert any(t.startswith("docs/figures/") for t in media)
    assert not [t for t in pages + media if not (ROOT / t).exists()]
    assert not [t for t in pages if t.endswith(readme.MEDIA)]
    assert all(url.startswith(repository) for url in project["urls"].values())


def test_a_readmes_web_links_and_anchors_stay_as_they_are() -> None:
    """Point pages at the repository and media at the raw files, and leave web addresses and anchors alone."""
    text = "[guide](docs/guide.md) ![fig](docs/figures/a.svg) [a sound](docs/audio/a.wav)"
    alone = "[the web](https://example.org/x.md) [here](#install) <mailto:someone@example.org>"
    assert readme.absolute(f"{text} {alone}", "https://github.com/someone/drum", "v1.2.3") == (
        "[guide](https://github.com/someone/drum/blob/v1.2.3/docs/guide.md) "
        "![fig](https://raw.githubusercontent.com/someone/drum/v1.2.3/docs/figures/a.svg) "
        f"[a sound](https://raw.githubusercontent.com/someone/drum/v1.2.3/docs/audio/a.wav) {alone}"
    )
