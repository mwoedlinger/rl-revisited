"""Compile all display equations in parallel into the toolchain's cache, so build.py is fast."""

import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "/Users/matthias/.claude/skills/educational-book/toolchain")
from content import ContentProcessor  # noqa: E402
from mathrender import MathRenderer  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).parent


class Collector:
    """Stands in for MathRenderer and records every equation."""

    def __init__(self) -> None:
        self.seen: set[tuple[str, bool]] = set()

    def render(self, latex: str, display: bool) -> SimpleNamespace:
        if display:  # inline math is typeset as text, see inline_math.py
            self.seen.add((latex.strip(), display))
        return SimpleNamespace(mathml="")


class AnyFigure(dict):
    def get(self, key, default=None):
        return f"images/fig_{key}.png"


def main() -> None:
    cache = ROOT / "build" / ".mathcache"
    cache.mkdir(parents=True, exist_ok=True)
    for png in cache.glob("eq_*.png"):  # drop files truncated by an interrupted build
        try:
            with Image.open(png) as im:
                im.load()
        except Exception:
            png.unlink()
    col = Collector()
    proc = ContentProcessor(col, AnyFigure())
    for f in [ROOT / "book/preface.md", *sorted((ROOT / "book/chapters").glob("ch*.md"))]:
        proc.process(1, f.read_text(), "x")
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        renderer = MathRenderer(tmp, str(cache))

        def job(eq: tuple[str, bool]) -> None:
            try:
                renderer.render(*eq)
            except Exception as exc:
                errors.append(f"{eq[0][:100]!r}: {str(exc)[-300:]}")

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(job, col.seen))
    print(f"{len(col.seen)} equations, {len(errors)} errors")
    print("\n".join(errors))


if __name__ == "__main__":
    main()
