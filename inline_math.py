"""Typeset inline LaTeX as real HTML text, so it shares the baseline and font of its line.

Kindle shows <math altimg=...> as an image standing on the baseline, which lifts inline
formulas above the text. Only the subset of LaTeX used in this book is supported; anything
else raises, so nothing can be dropped silently. Glyphs that e-reader fonts lack (blackboard
and calligraphic letters, accents) become tightly cropped images sized in em.
"""

import html
import re
from collections.abc import Callable

NB = "\u00a0"
GREEK = dict(alpha="α", beta="β", gamma="γ", delta="δ", epsilon="ϵ", varepsilon="ε", eta="η", theta="θ",
             lambda_="λ", mu="μ", pi="π", rho="ρ", sigma="σ", tau="τ", phi="ϕ", psi="ψ")
UPPER = dict(Phi="Φ", Delta="Δ")
RELATION = {"in": "∈", "propto": "∝", "sim": "~", "approx": "≈", "le": "≤", "ge": "≥", "leftarrow": "←", "|": "‖"}
BINARY = {"times": "×"}
SYMBOL = {"nabla": "∇", "infty": "∞", "sum": "∑", "dots": "…", "cdot": "·", "ell": "ℓ", "{": "{", "}": "}"}
FUNCTION = {"log", "ln", "exp", "max", "tanh"}
TOKEN = re.compile(r"\\[a-zA-Z]+|\\.|\d+(?:[.,]\d+)*|\s+|.", re.S)


class Converter:
    """Recursive-descent converter for one formula. `atom` maps LaTeX to an <img> tag."""

    def __init__(self, latex: str, atom: Callable[[str], str]) -> None:
        self.latex, self.atom = latex, atom
        self.tokens = [t for t in TOKEN.findall(latex) if not t.isspace()]
        self.pos = 0

    def convert(self) -> str:
        out = self.sequence(tight=False)
        if self.pos != len(self.tokens):
            raise ValueError(f"unbalanced braces in {self.latex!r}")
        nowrap = len(re.sub(r"<[^>]+>", "", out)) <= 14
        return f'<span class="{"im nw" if nowrap else "im"}">{out}</span>'

    def argument(self) -> str:
        """Raw LaTeX of the next group or token."""
        if self.tokens[self.pos] != "{":
            self.pos += 1
            return self.tokens[self.pos - 1]
        start, depth = self.pos + 1, 0
        while True:
            depth += {"{": 1, "}": -1}.get(self.tokens[self.pos], 0)
            self.pos += 1
            if depth == 0:
                return " ".join(self.tokens[start:self.pos - 1])

    def nested(self, latex: str, tight: bool) -> str:
        return Converter(latex, self.atom).sequence(tight)

    def sequence(self, tight: bool) -> str:
        """Convert until the end or a closing brace. `tight` drops spaces, as in scripts."""
        out: list[str] = []
        operand = False  # does an operand precede, i.e. is a minus sign binary?
        pad = lambda s: s if tight else f"{NB}{s} "
        while self.pos < len(self.tokens) and self.tokens[self.pos] != "}":
            t = self.tokens[self.pos]
            self.pos += 1
            name, was_operand, operand = t[1:] if t[0] == "\\" else None, operand, True
            if t in "^_":
                tag = "sup" if t == "^" else "sub"
                out.append(f"<{tag}>{self.nested(self.argument(), True)}</{tag}>")
            elif t == "{":
                out.append(self.sequence(tight))
                self.pos += 1
            elif t == "'":
                out.append("′")
            elif t in "+-":
                sign = "−" if t == "-" else "+"
                out.append(pad(sign) if was_operand else sign)
                operand = False
            elif t in "=<>":
                out.append(pad(html.escape(t)))
                operand = False
            elif t == ",":
                out.append("," if tight else f",{NB}")
                operand = False
            elif t in "([/|":
                out.append(t)
                operand = False
            elif t in ")].!" or t[0].isdigit():
                out.append(t)
            elif t == "*":
                out.append("*")
            elif t.isalpha():
                out.append(f"<i>{t}</i>")
            elif name in (",", ";", " "):
                operand = was_operand
            elif name == "mid":
                out.append("|" if tight else f"{NB}|{NB}")
                operand = False
            elif name in GREEK or name == "lambda":
                out.append(f"<i>{GREEK.get(name) or 'λ'}</i>")
            elif name in UPPER:
                out.append(UPPER[name])
            elif name in RELATION:
                out.append(pad(RELATION[name]))
                operand = False
            elif name in BINARY:
                out.append(pad(BINARY[name]))
                operand = False
            elif name in SYMBOL:
                out.append(SYMBOL[name])
                operand = name not in ("nabla", "sum")
            elif name in FUNCTION:
                nxt = self.tokens[self.pos] if self.pos < len(self.tokens) else ""
                lead = NB if out and was_operand and not tight else ""
                out.append(lead + name + ("" if nxt in ("(", "_", "") else NB))
                operand = False
            elif name in ("text", "mathrm"):
                out.append(self.argument().replace(" ", ""))
            elif name in ("mathbb", "mathcal", "bar", "hat"):
                out.append(self.atom(rf"\{name}{{{self.argument()}}}"))
            elif name == "sqrt":
                inner = self.argument()
                body = self.nested(inner, tight)
                out.append(f"√{body}" if len(inner) == 1 else f"√({body})")
            else:
                raise ValueError(f"unsupported token {t!r} in {self.latex!r}")
        joined = re.sub(r"</i><i>", "", "".join(out)).rstrip(" ")
        return re.sub(r"(max<sub>(?:(?!</sub>).)*</sub>)(?=<i>)", rf"\1{NB}", joined)
