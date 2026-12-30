"""Build the EPUB: parallel equation cache, then the skill's builder with project-specific math.

The changes are applied here so that the shared toolchain stays unchanged:
  * inline math becomes HTML text on the baseline of its line (inline_math.py);
  * in display equations, limits of sum, prod, max and min sit below the symbol;
  * thin spaces are added around log and ln, and before exp.
"""

import hashlib
import html
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent
sys.path[:0] = [str(ROOT), "/Users/matthias/.claude/skills/educational-book/toolchain"]

import build  # noqa: E402
import prewarm_math  # noqa: E402
from epub import EpubBuilder  # noqa: E402
from inline_math import Converter  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from latex2mathml.converter import convert  # noqa: E402
from mathrender import MathRenderer  # noqa: E402

THIN = '<mspace width="0.1667em"/>'


def build_mathml(self: MathRenderer, latex: str, display: bool, altimg: str) -> str:
    """Replacement for MathRenderer._build_mathml."""
    mode = "block" if display else "inline"
    source = re.sub(r"\\(sum|prod|max|min)(?=_)", r"\\\1\\limits", latex) if display else latex
    raw = convert(source, display=mode)
    body = re.sub(r"<mi>(log|ln)</mi>", rf"{THIN}<mi>\1</mi>{THIN}", raw[raw.index(">") + 1:])
    body = body.replace("<mi>exp</mi>", f"{THIN}<mi>exp</mi>")
    if re.search(r"\\[a-zA-Z]", body):
        raise ValueError(f"LaTeX command left in MathML: {latex!r}")
    return (f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="{mode}" '
            f'altimg="{altimg}" alttext="{html.escape(latex, quote=True)}">{body}')


EM_PX = 10 * 300 / 72.27  # the equations are set in 10 pt at 300 dpi
SCALE = 1.08  # Computer Modern runs a little small next to e-reader fonts
DESCENT = {r"\hat{q}": 0.194}  # depth below the baseline, in em
EXTRA_CSS = """
/* Inline math set as text */
.im { font-style: normal; }
.im i { font-style: italic; }
.im sub, .im sup { font-size: 0.7em; line-height: 0; }
.im sub { vertical-align: sub; }
.im sup { vertical-align: super; }
.im img { width: auto; margin: 0; padding: 0; border: 0; }
.nw { white-space: nowrap; }
"""
block_render, write_css = MathRenderer.render, EpubBuilder.write_css


def render(self: MathRenderer, latex: str, display: bool):
    """Display math as before; inline math as text, with images only for rare glyphs."""
    if display:
        return block_render(self, latex, display)

    def atom(tex: str) -> str:
        name = f"atom_{hashlib.sha1(tex.encode()).hexdigest()[:10]}.png"
        cached = Path(self.cache_dir) / name
        if not cached.exists():
            self._compile_png(tex, False, str(cached))
            with Image.open(cached) as im:
                tight = im.convert("L").crop(ImageOps.invert(im.convert("L")).point(lambda v: 255 * (v > 40)).getbbox())
            tight.save(cached)
        with Image.open(cached) as im:
            height = im.height / EM_PX * SCALE
            im.save(Path(self.image_dir) / name)
        depth = DESCENT.get(tex, 0) * SCALE
        align = f"{-depth:.3f}em" if depth else "baseline"
        return (f'<img src="images/{name}" alt="{html.escape(tex)}" '
                f'style="height:{height:.3f}em;vertical-align:{align}"/>')

    return SimpleNamespace(mathml=Converter(latex.strip(), atom).convert())


if __name__ == "__main__":
    prewarm_math.main()
    MathRenderer._build_mathml = build_mathml
    MathRenderer.render = render
    EpubBuilder.write_css = lambda self, css: write_css(self, css + EXTRA_CSS)
    build.main()
