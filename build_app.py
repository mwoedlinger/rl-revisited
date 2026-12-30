"""Convert the book's chapters into app/content.js for the interactive course.

Figures become live experiments with the same id, and extra blocks (experiments, derivations)
are inserted after the headings listed in AFTER. Run: python build_app.py
"""

import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).parent
APP = ROOT / "app"
SHORT = ["The RL problem", "Learning values", "Deep values", "Policy gradients", "TRPO to PPO", "Off-policy learning",
         "Planning", "Scarce reward", "Self-play", "A toolbox for any game", "RLHF", "DPO", "GRPO and reasoning", "The frontier"]

# (chapter, heading) -> blocks added at the end of that heading's text
AFTER = {
    (1, "What the discount factor does"): ["lab:horizon"],
    (1, "Why iterating the Bellman equation works"): ["derive:contraction"],
    (1, "The smallest RL problem: bandits"): ["lab:bandit"],
    (2, "Bridging the two"): ["derive:lambda"],
    (2, "Learning and planning together"): ["lab:dyna"],
    (3, "What breaks"): ["lab:two_state"],
    (4, "The policy gradient theorem"): ["derive:pg"],
    (4, "Entropy, collapse and the shape of the landscape"): ["lab:collapse"],
    (5, "TRPO: the constrained problem"): ["derive:tilt"],
    (5, "What to watch"): ["lab:clinic"],
    (6, "TD3: three patches"): ["lab:critic_exploit"],
    (6, "When simulation is nearly free"): ["lab:simspeed"],
    (7, "Learning in imagination: Dreamer"): ["lab:model_err"],
    (8, "Shaping the reward"): ["lab:shaping"],
    (8, "Imitation learning"): ["lab:compounding"],
    (9, "Hidden information"): ["lab:cfr"],
    (9, "Measuring progress"): ["lab:elo"],
    (10, "Curriculum and opponents"): ["link:arena"],
    (10, "When it does not learn"): ["lab:clinic"],
    (11, "The regularised objective"): ["derive:rlhf", "lab:tilt_lab"],
    (12, "The derivation"): ["derive:dpo"],
    (13, "From REINFORCE to GRPO"): ["derive:rloo"],
    (13, "Dividing by the length: Dr. GRPO"): ["lab:group_adv"],
    (13, "Does the choice matter?"): ["lab:scaling"],
    (14, "From answers to agents"): ["lab:mask"],
}
LABELS = {"INTUITION": "Intuition", "KEY": "Key idea", "EXAMPLE": "Worked example", "PITFALL": "Common pitfall",
          "NOTE": "Note", "BACKGROUND": "Background and outlook"}


def inline(text: str) -> str:
    """Inline Markdown to HTML. Formulas are left in <span class=m> for KaTeX."""
    keep: list[str] = []

    def stash(fragment: str) -> str:
        keep.append(fragment)
        return f"\x00{len(keep) - 1}\x00"

    text = re.sub(r"(?<!\\)\$([^$]+)\$", lambda m: stash(f'<span class="m">{html.escape(m[1])}</span>'), text)
    text = re.sub(r"`([^`]+)`", lambda m: stash(f"<code>{html.escape(m[1])}</code>"), text)
    text = html.escape(text.replace(r"\$", "$"), quote=False)
    text = re.sub(r"\b([Tt])his book\b", r"\1his course", text)
    text = text.replace("the rest of the book", "the rest of the course").replace("throughout the book", "throughout the course")
    text = text.replace("two halves of this course", "two halves of this course")
    text = re.sub(r"\[\[(.+?)\]\]", lambda m: f'<dfn>{m[1]}</dfn>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*(.+?)\*", r"<em>\1</em>", text)
    text = re.sub(r"arXiv (\d{4}\.\d{5})", r'<a href="https://arxiv.org/abs/\1">arXiv \1</a>', text)
    text = re.sub(r"\bChapter (\d+)\b", lambda m: f'<a href="#l{m[1]}-1">Lesson {m[1]}</a>' if int(m[1]) < 15 else m[0], text)
    text = re.sub(r"\bChapters (\d+)\b", r"Lessons \1", text)
    text = re.sub(r"\(Ch\. (\d+, \d+)\)", r"(Lessons \1)", text)
    text = re.sub(r"\(Ch\. (\d+)\)", r"(Lesson \1)", text)
    text = re.sub(r"\b(this|next|previous|the|a|nine) chapter(s?)\b", r"\1 lesson\2", text, flags=re.I)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m[1])], text)


def table(rows: list[str]) -> str:
    cells = [[inline(c.strip()) for c in r.strip().strip("|").split("|")] for r in rows]
    head = "".join(f"<th>{c}</th>" for c in cells[0])
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in cells[2:])
    return f'<div class="scroll"><table class="stack"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def blocks(lines: list[str]) -> list[str]:
    """Block-level Markdown to a list of HTML strings."""
    out, i = [], 0
    while i < len(lines):
        s = lines[i]
        if not s.strip():
            i += 1
        elif s.startswith("$$"):
            j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("$$"))
            out.append(f'<div class="eq">{html.escape(" ".join(lines[i + 1:j]))}</div>')
            i = j + 1
        elif s.startswith("```"):
            j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("```"))
            out.append("<pre>" + html.escape("\n".join(lines[i + 1:j])) + "</pre>")
            i = j + 1
        elif m := re.match(r"!\[fig:(\w+)\] (.*)", s):
            out.append(f'<div data-lab="{m[1]}" data-cap="{html.escape(re.sub(r"<[^>]+>", "", inline(m[2])))}"></div>')
            i += 1
        elif s.startswith(">"):
            j = i
            while j < len(lines) and lines[j].startswith(">"):
                j += 1
            body = [re.sub(r"^> ?", "", x) for x in lines[i:j]]
            out.append(f'<aside class="{body[0].lower()}"><h4>{LABELS[body[0].strip()]}</h4>{"".join(blocks(body[1:]))}</aside>')
            i = j
        elif s.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(table(lines[i:j]))
            i = j
        elif m := re.match(r"(- |\d+\. )", s):
            j, tag = i, "ul" if s.startswith("- ") else "ol"
            while j < len(lines) and re.match(r"- |\d+\. ", lines[j]):
                j += 1
            out.append(f"<{tag}>" + "".join(f"<li>{inline(re.sub(r'^(- |[0-9]+[.] )', '', x))}</li>" for x in lines[i:j]) + f"</{tag}>")
            i = j
        elif s.startswith("### "):
            out.append(f"<h3>{inline(s[4:])}</h3>")
            i += 1
        else:
            out.append(f"<p>{inline(s)}</p>")
            i += 1
    return out


def extra(spec: str) -> str:
    kind, name = spec.split(":")
    return f'<div data-{kind}="{name}"></div>'


def chapter(n: int, path: Path) -> dict:
    lines = path.read_text().splitlines()
    title = lines[0].removeprefix("# ")
    starts = [i for i, s in enumerate(lines) if s.startswith("## ")] + [len(lines)]
    lesson = {"n": n, "title": title, "short": SHORT[n - 1] if n <= 14 else "Reference", "lead": inline(" ".join(lines[1:starts[0]]).strip()), "sections": []}
    used = set()
    for a, b in zip(starts, starts[1:]):
        name = lines[a][3:]
        parts, current = [[]], [name]
        for s in lines[a + 1:b]:
            if s.startswith("### "):
                parts.append([])
                current.append(s[4:])
            parts[-1].append(s)
        body = ""
        for head, part in zip(current, parts):
            body += "\n".join(blocks(part))
            if (n, head) in AFTER:
                used.add((n, head))
                body += "".join(map(extra, AFTER[n, head]))
        lesson["sections"].append({"title": "Recap" if name == "Summary" else name, "html": body})
    missing = {k for k in AFTER if k[0] == n} - used
    assert not missing, missing
    return lesson


def main() -> None:
    lessons = [chapter(i, p) for i, p in enumerate(sorted((ROOT / "book/chapters").glob("ch*.md")), 1)]
    (APP / "content.js").write_text("// Generated by build_app.py from book/chapters. Do not edit.\nwindow.COURSE = " + json.dumps(lessons, ensure_ascii=False, indent=1).replace("</", "<\\/") + ";\n")
    for f in (ROOT / "build/OEBPS/images").glob("fig_*.png"):
        shutil.copy(f, APP / "img" / f.name)
    print(len(lessons), "lessons,", sum(len(c["sections"]) for c in lessons), "sections")


if __name__ == "__main__":
    main()
