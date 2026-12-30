# Book-specific header

Audience: ML PhD (computer vision), MSc in physics and mathematics, took a Sutton & Barto course in 2021. Graduate level, no ML basics.
Thread: every algorithm answers three questions: where does the data come from, what is the learning target, what keeps the update stable?
Style: compact and plain. Pseudocode only. Preprint and contested claims are labelled as such. Figures from experiments/ are toy results and say so.

# Authoring Spec — Educational Book Chapters

This spec is handed verbatim to each chapter-writing subagent. It defines the
markup dialect the toolchain parses and the pedagogical structure every chapter
must follow. When starting a new book, copy this file into the book project as
`book/AUTHORING_SPEC.md` and prepend a short book-specific header (audience,
tone, prerequisites) — but keep the MARKUP and MATH rules unchanged, because the
parser depends on them.

## Reader & philosophy (customize the audience line per book)

You are writing ONE chapter of a multi-chapter book for a technically strong
reader who wants **depth WITH intuition** — not a cookbook. Motivate before you
formalize. Be precise; when you state a result, give its conditions.

## Non-negotiable chapter structure

Every chapter MUST follow this arc, and every major *topic/section* within the
chapter MUST itself follow the micro-arc: **intuition first → clear ordered
explanation → background/outlook**.

1. Start with `# <Chapter Title>` (exactly one H1, the first line). Do NOT put a
   "Chapter N —" prefix in the title; the builder adds a consistent one.
2. A short opening paragraph framing why this chapter matters.
3. For each major section (`## Section`):
   - Open with a `> INTUITION` callout OR an intuition paragraph before any math.
   - Then explain the topic clearly and in logical order, introducing notation
     deliberately, with worked reasoning.
   - Where useful, add `> EXAMPLE`, `> PITFALL`, or `> KEY` callouts.
   - Close the topic (or the chapter) with a `> BACKGROUND` callout giving
     historical context, connections to other ideas, and an outlook / further
     reading pointer.
4. End the chapter with a `## Summary` section: a tight bullet list of takeaways.

Aim for roughly 1800–2800 words of substantive content per chapter (adjust per
book). Go deep — derive or justify key results, don't just assert them.

## Markup format (a small Markdown dialect — follow EXACTLY)

Blocks are separated by BLANK LINES.

- `# H1`, `## H2`, `### H3` for headings.
- Plain paragraphs: just text (wrapped lines are joined automatically).
- Inline math: `$ ... $`  e.g. `the estimator $\hat\theta$ converges`.
- Display math: a block that starts with `$$` on its own line and ends with `$$`
  on its own line.
- Bold `**word**`, italic `*word*`, code `` `code` ``.
- Defined term (first use of a key term): `[[term]]`.
- Literal dollar sign in prose: write `\$` (e.g. `\$10`).
- Unordered list: lines starting with `- `. Ordered list: `1. `, `2. `, ...
- Table (first row is header, optional `| --- | --- |` separator allowed).
- Callout box: consecutive lines beginning with `> `. The FIRST word (ALL CAPS)
  is the label and is stripped from the shown text. Allowed labels:
  `INTUITION`, `KEY`, `EXAMPLE`, `PITFALL`, `NOTE`, `BACKGROUND`, `OUTLOOK`.
  A callout may contain multiple paragraphs (blank `>` line between them) and a
  display equation.
- Figure reference (only for figure ids you are explicitly given):
  `![fig:NAME] Caption text.` — one figure line as its own block. Never invent
  figure names; only use ids from the list in your task.
- Fenced code block: triple backticks, for pseudo-code / recipes (rendered
  monospace). Use sparingly.

## MATH RULES (critical — the renderer is strict)

Math is rendered by real LaTeX (tectonic) AND converted to MathML
(`latex2mathml`). To keep BOTH happy:

- Use standard `amsmath`/`amssymb`/`mathtools` only.
- Matrices: `\begin{pmatrix} a & b \\ c & d \end{pmatrix}` (works). Piecewise:
  `\begin{cases} ... \end{cases}` (works).
- DO NOT use `\begin{aligned}`, `\begin{align}`, `\begin{array}`, or `&`
  alignment in DISPLAY math. Write multi-line derivations as SEPARATE
  consecutive `$$ ... $$` blocks (one equation per block).
- DO NOT define `\newcommand` macros; DO NOT use `\label`, `\ref`, `\tag`, or
  `\begin{equation}`.
- Keep each display equation to a single expression. No `\\` line breaks except
  inside pmatrix/bmatrix/cases.
- In inline math do NOT use `$$` and do not nest `$`.

## Tone & quality

- Rigorous and correct. Prefer concrete numbers and figures for intuition.
- Connect ideas across chapters ("as we saw in Chapter N …").
- No filler. Every paragraph should teach something.

Write ONLY the chapter markup to the target file. No preamble, no meta commentary.
