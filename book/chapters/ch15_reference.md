# Reference: Notation, Cheat Sheet, Reading List

This chapter is for looking things up. It collects the notation, one-line summaries of the algorithms, the formulas that recur most often, and suggestions for further reading.

## Notation

| Symbol | Meaning |
| --- | --- |
| $s, a, r$ | State, action, reward |
| $o$ | Observation, when the state is not fully visible |
| $\pi_\theta$ | Policy with parameters $\theta$ |
| $\gamma$ | Discount factor |
| $G_t$ | Return from time $t$ |
| $V, Q, A$ | State value, action value, advantage |
| $\delta_t$ | TD error |
| $\lambda$ | Trace or GAE parameter |
| $\bar\theta$ | Target network parameters |
| $\varepsilon$ | Exploration rate (Chapter 2) or clip range (Chapters 5 and 13) |
| $\alpha$ | Step size (Chapter 2) or entropy temperature (Chapter 6) |
| $\beta$ | Weight of the KL penalty |
| $x, y$ | Prompt, answer |
| $G$ | Group size in GRPO |

## Algorithms at a glance

| Algorithm | Data | Learning target | Stabiliser |
| --- | --- | --- | --- |
| Q-learning | Any | One-step bootstrap with max | Small step size |
| DQN | Replay buffer | Bootstrap from target network | Target network, replay |
| PQN | Parallel on-line rollouts | λ-return | LayerNorm |
| A2C | On-policy | GAE | Single step per batch |
| PPO | On-policy, few epochs | GAE | Clipped ratio |
| SAC | Replay buffer | Soft bootstrap, min of two critics | Entropy, target networks |
| AlphaZero | Self-play with search | Visit counts and result | Supervised loss |
| MuZero | Self-play or environment | Search policy, n-step value | Learned latent model |
| DreamerV3 | Replay and imagination | λ-return in the model | Two-hot targets, normalisation |
| MAPPO | On-policy, all agents | GAE with central critic | Clipped ratio |
| DPO | Fixed preference pairs | Implicit reward difference | Reference model |
| GRPO | On-policy groups | Group-normalised reward | Clipped ratio, optional KL |
| GSPO | On-policy groups | Group-normalised reward | Ratio per answer, clipped |
| CISPO | On-policy or slightly stale | Group-normalised reward | Truncated weights |
| OPD | Student's samples | Teacher's distribution | Dense signal |

## Formulas worth remembering

The TD error and generalised advantage estimation:

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t), \qquad \hat{A}_t = \delta_t + \gamma \lambda \hat{A}_{t+1}
$$

The policy gradient:

$$
\nabla_\theta J = \mathbb{E}\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, A(s_t, a_t) \right]
$$

The clipped objective of PPO, with ratio $r_t$:

$$
\mathbb{E}\left[ \min\left( r_t \hat{A}_t,\; \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon) \hat{A}_t \right) \right]
$$

The exponential tilt, which solves "maximise the score while staying close to a prior":

$$
\operatorname{argmax}_\pi \left\{ \mathbb{E}_\pi[f] - \beta D_{\mathrm{KL}}(\pi \,\|\, \pi_0) \right\} = \frac{\pi_0 \exp(f/\beta)}{\mathbb{E}_{\pi_0}[\exp(f/\beta)]}
$$

| Where it appears | Prior | Score |
| --- | --- | --- |
| Natural gradient, trust region (Ch. 4, 5) | Old policy | Advantage |
| SAC (Ch. 6) | Uniform | Q-value |
| Weighted cloning in offline RL (Ch. 8) | Data policy | Advantage |
| RLHF (Ch. 11) | SFT model | Reward model |
| DPO (Ch. 12) | Reference model | Implicit reward |

## Rules of thumb

- The effective horizon is about $1/(1-\gamma)$ decisions.
- PPO: KL per update around 0.01, clip fraction between 0.05 and 0.3.
- The standard error of a win rate is about $0.5/\sqrt{n}$. Telling 55 from 50 per cent takes about 400 games.
- The signal from a binary reward is proportional to $p(1-p)$. Aim for intermediate success rates.
- Best-of-n costs about $\log n - (n-1)/n$ nats of KL.
- With identical weights, all probability ratios must equal 1.
- Bootstrap at time limits. Do not bootstrap at real endings.

## Annotated reading list

### Foundations

- **Sutton and Barto, Reinforcement Learning: An Introduction** (2nd edition, 2018). Still the reference for Part I.
- **Schulman and colleagues, High-Dimensional Continuous Control Using GAE** (arXiv 1506.02438). The clearest treatment of bias and variance in advantage estimation.
- **Schulman and colleagues, Proximal Policy Optimization Algorithms** (arXiv 1707.06347). Short and readable.
- **Engstrom and colleagues, Implementation Matters in Deep Policy Gradients** (arXiv 2005.12729). Read it before believing any comparison.
- **Haarnoja and colleagues, Soft Actor-Critic Algorithms and Applications** (arXiv 1812.05905). The version with automatic temperature.

### Modern deep RL

- **Gallici and colleagues, Simplifying Deep Temporal Difference Learning** (arXiv 2407.04811). PQN, with theory for LayerNorm.
- **Lee and colleagues, SimBa** and **SimbaV2** (arXiv 2410.09754 and 2502.15280). Architectures for scaling critics.
- **Nauman and colleagues, Bigger, Regularized, Optimistic** (arXiv 2405.16158). Careful ablations on scaling.
- **Seo and colleagues, FastTD3** (arXiv 2505.22642). Off-policy learning with massive parallelism.
- **Hafner and colleagues, Mastering Diverse Domains through World Models** (arXiv 2301.04104). DreamerV3, full of reusable techniques.
- **Hansen and colleagues, TD-MPC2** (arXiv 2310.16828). Planning in a latent space for continuous control.

### Games and multiple agents

- **Silver and colleagues, AlphaZero** (arXiv 1712.01815) and **Schrittwieser and colleagues, MuZero** (arXiv 1911.08265).
- **Yu and colleagues, The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games** (arXiv 2103.01955). Practical advice for teams.
- **Lin and colleagues, TiZero** (arXiv 2302.07515). Curriculum plus self-play for football.

### Post-training of language models

- **Ouyang and colleagues, InstructGPT** (arXiv 2203.02155). The classic pipeline.
- **Gao and colleagues, Scaling Laws for Reward Model Overoptimization** (arXiv 2210.10760). Goodhart's law, measured.
- **Rafailov and colleagues, Direct Preference Optimization** (arXiv 2305.18290).
- **Ahmadian and colleagues, Back to Basics** (arXiv 2402.14740). Why REINFORCE is often enough.
- **Shao and colleagues, DeepSeekMath** (arXiv 2402.03300). Origin of GRPO.
- **DeepSeek-AI, DeepSeek-R1** (arXiv 2501.12948). Read the supplement, including the failed attempts.
- **Liu and colleagues, Understanding R1-Zero-Like Training** (arXiv 2503.20783). Dr. GRPO and a critical look at base models.
- **Yu and colleagues, DAPO** (arXiv 2503.14476), **Zheng and colleagues, GSPO** (arXiv 2507.18071), **MiniMax-M1 with CISPO** (arXiv 2506.13585).
- **Khatri and colleagues, The Art of Scaling Reinforcement Learning Compute for LLMs** (arXiv 2510.13786). The most systematic comparison so far.

### Current directions

- **Zhang and colleagues, The Landscape of Agentic Reinforcement Learning for LLMs** (arXiv 2509.02547). A broad survey.
- **Song and Zheng, A Survey of On-Policy Distillation for Large Language Models** (arXiv 2604.00626).
- **Shen and colleagues, A First-Principles Derivation of LLM Policy Optimization** (arXiv 2606.16733). Organises the GRPO family by which factor of the objective each method changes.
- **Yue and colleagues** (arXiv 2504.13837), **ProRL** (arXiv 2505.24864) and **Sharpening Tax** (arXiv 2610.01509). Three contributions to the dispute in Chapter 14.

## Summary

- Everything in this book is a choice of data source, learning target and stabiliser.
- When something fails, check in this order: environment, reward frequency, value scale, update size, exploration.
- When reading, look for the baseline, the number of seeds and the compute budget first.
