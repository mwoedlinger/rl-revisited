# Reinforcement Learning, Revisited

[![Open the web app](https://img.shields.io/badge/web_app-open_online-c8321f?style=for-the-badge)](https://mwoedlinger.github.io/rl-revisited/)

**TL;DR:** This is a web app and accompanying ebook that I created as a refresher on RL. It is designed for someone who has taken a course in RL based on Sutton and Barto's textbook and wants to catch up on recent developments (with some extra sections on building game bots, since I'm participating in a competition with friends).

A compact Kindle book: a Sutton and Barto refresher, the modern deep RL toolbox, a general
approach to building game bots, and LLM post-training up to the end of 2026.

**Output:** `Reinforcement Learning Revisited.epub` (a rebuild writes `Reinforcement_Learning_Revisited.epub`)

## Contents

- **Part I, Foundations:** 1 The RL Problem, 2 Learning Values, 3 Values with Neural Networks, 4 Policy Gradients
- **Part II, Toolbox:** 5 TRPO to PPO, 6 Off-Policy and Fast Simulation, 7 Planning and World Models, 8 When Reward Is Scarce
- **Part III, Games:** 9 Self-Play and Multi-Agent Learning, 10 A Toolbox for Any Game
- **Part IV, LLM post-training:** 11 RLHF, 12 DPO, 13 GRPO and Reasoning Models, 14 The Frontier
- 15 Reference: notation, cheat sheet, reading list

## Send to Kindle

Upload the `.epub` at amazon.com/sendtokindle, or email it to your `@kindle.com` address.

## Rebuild

```bash
python3 -m venv .venv && ./.venv/bin/pip install matplotlib latex2mathml Pillow numpy torch
./.venv/bin/python build_book.py                 # use this, not the skill's build.py (project-specific math)
./.venv/bin/python experiments/tabular.py        # also ppo_cartpole, games, lm_toys: figure data
```

Inline math is typeset as text by `inline_math.py`; display equations are MathML with a PNG fallback.
The cover is option 1 of `cover_options.py`; `cover.py` writes it to `assets/cover.png` (run it before building).
The alternatives are in `assets/cover_options/`.

Text is in `book/`, figures in `figures.py`, and the experiments behind them in `experiments/`.

## Interactive course

Use it online at <https://mwoedlinger.github.io/rl-revisited/>, or open `app/index.html` in a browser. No server, build step or internet connection is needed.

- `.github/workflows/pages.yml` publishes `app/` to GitHub Pages on every push that changes it.
- `build_app.py` turns the chapters into `app/content.js`. Run `.venv/bin/python build_app.py` after editing a chapter.
- `app/js/labs1.js` to `labs3.js` hold the experiments, `arena.js` the football game, `nn.js` the small networks.
- `app/js/exercises.js` and `derivations.js` hold the exercises and the step-by-step derivations.
- `app/js/store.js` saves progress in the browser, and in the page's private storage when it is published.
