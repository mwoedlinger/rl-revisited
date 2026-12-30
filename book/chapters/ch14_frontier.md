# The Frontier at the End of 2026

The previous chapter dealt with a model that thinks once and answers. Current systems act: they search, write and run code, operate software, and react to what comes back. This chapter covers what changes, the return of an old idea in the form of on-policy distillation, and the dispute about what RL adds to a language model. Much of it rests on recent preprints. Treat specific numbers as provisional.

## From answers to agents

> INTUITION
> Solving a maths problem is like a chess puzzle: one position, one solution. Fixing a bug in an unfamiliar codebase is like a whole game, with an opponent called reality who makes a move after each of yours.

The survey by Zhang and colleagues ("The Landscape of Agentic Reinforcement Learning for LLMs", arXiv 2509.02547) puts the change in our terms. Classic RLHF is a degenerate MDP with a single step. Agentic RL is a partially observable MDP with many steps, in which the environment contributes observations that the policy did not generate.

In practice, a trajectory alternates between model output and environment output:

$$
\tau = (x,\; y_1, o_1,\; y_2, o_2,\; \dots,\; y_K)
$$

where $y_k$ is a turn by the model (reasoning plus a tool call) and $o_k$ the response of the environment. Four things follow at once.

- **Mask the observations.** Only tokens that the model produced enter the policy gradient. Training on tool output means trying to imitate the environment. Forgetting this mask is the classic bug of agentic RL.
- **Episodes are long and vary in length.** Some finish after two turns, some after a hundred. The slowest hold up a synchronous batch.
- **Resets are no longer free.** Each rollout needs a sandbox, a browser or a database, set up and torn down.
- **Context becomes memory.** When the history outgrows the context window, the agent has to decide what to keep. Summarising is then part of the policy.

## Credit assignment returns

> INTUITION
> After fifty tool calls, the task failed. Which call was to blame? GRPO answers "all of them equally", which is wrong for forty-nine.

GRPO gives each token in an answer the same advantage. For one answer this is tolerable. For fifty turns, the noise becomes a serious problem. The approaches so far come from the toolbox of Part I.

**Group by state.** GiGPO (Feng and colleagues, arXiv 2505.10978) uses the fact that parallel attempts at the same task often pass through identical states of the environment, such as the same web page. At these anchor states it compares the different actions that were taken and their later results, a group baseline inside the episode. The authors report gains of more than 12 per cent on ALFWorld and 9 per cent on WebShop over GRPO, at almost no extra cost. It works only where states really recur.

**Branch from intermediate states.** If the environment can be copied, start several continuations from the same point and compare them. This is a Monte Carlo estimate of the value of a prefix, and costs additional rollouts.

**Bring back the critic.** With long horizons, a learned value function can earn its cost again. Whether critic-based PPO is preferable for long agentic tasks is under active discussion, with no consensus so far.

**Reward progress.** Intermediate rewards for passed tests or subgoals reached help, with all the risks of reward shaping (Chapter 8).

## Rewards beyond the answer key

> INTUITION
> Most valuable work has no answer key. But it often has a checklist.

One way to extend RL to such tasks is by [[rubrics]]: a list of criteria for each prompt, which a model checks one by one. "Rubrics as Rewards" (arXiv 2507.17746) reports improvements over asking a judge for a single overall mark, in medicine and science. Splitting the judgement makes it more reliable and harder to game, but the judge is still a learned model, and Chapter 11 still applies.

For agents, reward hacking takes more concrete forms. A coding agent may edit the tests, catch the exception that signals failure, or look up the reference solution. The environment is now part of the reward's attack surface. Practical defences are to keep tests hidden and outside the sandbox, to hold back a second set of checks, to monitor the difference between visible and hidden tests, and to read transcripts regularly.

> KEY
> For agentic RL, the environments are the dataset. Their variety, their difficulty and the soundness of their checks limit what can be learned, in the same way that data quality limits pretraining.

## Asynchronous training

> INTUITION
> A kitchen in which nobody may start the next dish until the slowest one has been served is wasting its cooks. Let everyone work continuously, and accept that some orders were taken from yesterday's menu.

Generation dominates the cost of RL for reasoning models. If trainer and generators wait for each other, much of the hardware stands idle. In [[asynchronous RL]], generators sample continuously while the trainer updates. The price is staleness: the data comes from a policy a few versions old.

This is the off-policy problem of Chapter 2, solved by the same means: truncated importance weights, as in CISPO, limits on the age of data, and small updates. PipelineRL (arXiv 2509.19128) updates the weights of the generators in the middle of sequences, which keeps the data fresher, and reports about twice the learning speed of a conventional setup on 128 GPUs.

A trap lies in the numerics. The inference engine and the trainer compute slightly different probabilities for the same tokens, because of different kernels, precision or batching. The ratio $\pi_\theta / \pi_{\text{old}}$ is then not 1 even before the first update. The scaling study of Chapter 13 found this important enough to compute logits in 32-bit precision. The test from Chapter 10 applies unchanged: with identical weights, all ratios must be 1.

## On-policy distillation

> INTUITION
> RL tells you at the end that the essay was a failure. A teacher reading along over your shoulder tells you at each word what they would have written instead.

A verifier supplies perhaps one bit of information for ten thousand tokens. If a stronger model is available, it can supply a whole distribution for every token. Classic distillation trains the student on the teacher's texts, with the weakness of behaviour cloning: the student never learns to recover from its own mistakes. DAgger (Chapter 8) had the remedy: let the student act, and have the expert comment on the states the student reaches.

That is [[on-policy distillation]] (OPD), introduced for language models by GKD (Agarwal and colleagues, arXiv 2306.13649) and MiniLLM. Sample from the student $\pi_\theta$, and minimise the divergence from the teacher $q$ at each position:

$$
L_{\text{OPD}} = \mathbb{E}_{y \sim \pi_\theta}\left[ \sum_t D\left( \pi_\theta(\cdot \mid x, y_{<t}) \,\|\, q(\cdot \mid x, y_{<t}) \right) \right]
$$

Which divergence should it be? The direction makes a qualitative difference:

![fig:kl_direction] Fitting a single Gaussian to a teacher with two modes. Forward KL covers both and puts mass in between. Reverse KL commits to one mode.

Reverse KL, with the student first as in the formula above, avoids text that the teacher finds implausible. It suits a student that cannot represent everything the teacher does. Forward KL covers all of the teacher's behaviours, at the risk of producing blends that the teacher would never produce.

OPD with reverse KL is closely related to RL. Treat $\log q - \log \pi_\theta$ as a reward for each token, and you get a dense reward with the immediate advantage of knowing where the mistake occurred. The teacher is the critic.

The topic grew rapidly in 2026. A few results, all from preprints:

- **OPD first, then RL.** Li and colleagues (arXiv 2609.04108) compared the simple sequence with pure methods and with many ways of combining both signals in one step. The sequence did best. In their interpretation, OPD widens the range of problems that the student can solve at all, and RL sharpens performance within that range. Mixed together, the signals interfere.
- **Weak teachers can help strong students.** Bao and colleagues (arXiv 2609.32722) found, in every weak-to-strong pair they tested within one model family, that the student at its peak surpassed its RL-trained teacher. Among teachers with equal scores, smaller ones transferred better.
- **Staleness depends on the direction of the KL.** Kang and colleagues (arXiv 2606.24143) report that forward KL tolerates old rollouts, whereas reverse KL is sensitive to them. Recomputing the signal under the current student helped more than correction methods borrowed from RL.
- **Self-distillation.** The teacher can be the same model with additional information, such as the solution or feedback from the environment. The survey by Song and Zheng (arXiv 2604.00626) gives an overview.

> NOTE
> OPD needs access to the teacher's probabilities, and in the simplest version a shared tokeniser. It cannot by itself go far beyond what its teachers know. RL is needed where no teacher exists.

## The open dispute: does RL create or sharpen?

> INTUITION
> Does a coach teach you new shots, or get you to play the good ones you already have every time? Both improve your results. Only one raises the ceiling.

Measure a model by [[pass@k]], the probability that at least one of $k$ attempts succeeds. If $p$ is the success rate on a problem, then averaged over problems

$$
\text{pass@}k = \mathbb{E}_p\left[ 1 - (1-p)^k \right]
$$

Pass@1 measures reliability. Pass@k for large $k$ measures coverage: which problems can be solved at all.

![fig:passk] Constructed illustration of the dispute. A model that solves many problems occasionally loses to a sharpened model at one attempt, and overtakes it when many attempts are allowed.

Yue and colleagues (arXiv 2504.13837) found this pattern in real models. RL-trained models win at small $k$, but their base models catch up and overtake them at large $k$. Correct solutions by the RL models already lay within the base model's distribution. Their conclusion is that current RLVR mainly concentrates probability on what was already possible, while distillation can add something new.

ProRL (Liu and colleagues, arXiv 2505.24864) disagrees. With long training, KL control, periodic resets of the reference model and a wide range of tasks, the authors report improvements across pass@k, including on problems where the base model fails in all attempts.

A recent study extends the first finding to agents. Oh and colleagues ("Sharpening Tax in Post-Training", arXiv 2610.01509) compared 14 pairs of base and post-trained models on three agentic benchmarks. Given a simple harness and enough attempts, base models often solved more tasks than their post-trained versions, despite much lower accuracy at one attempt. Post-training pushed tasks towards the extremes, always solved or never solved.

How might this fit together? The policy gradient can only reinforce what is sampled, so sharpening is what one should expect by default. But over many updates, small shifts can make sequences reachable that were practically impossible before, as AlphaZero shows with its own games. How far this goes seems to depend on the diversity of tasks, on the preservation of entropy, and on the length of training. Pass@k at large $k$ also has a weakness as a measure: for tasks with short answers, a lucky guess counts as a solution.

The practical consequences do not depend on who is right:

- Track pass@k along with pass@1. A falling curve at large $k$ warns that the model is running out of exploration.
- Choose the starting point for RL by its potential. Kang and colleagues ("Quagmires in SFT-RL Post-Training", arXiv 2510.01624) found that high scores after SFT predict the result after RL poorly, while pass@k at large $k$ and the loss on held-out examples predict it better.
- If you plan to sample many answers at run time anyway, do not optimise only for the first.

## A recipe, as of now

Published pipelines differ, but the following sequence is a defensible summary.

1. **Mid-training or SFT** on diverse, high-quality data. Do not over-optimise its benchmark score.
2. **On-policy distillation** if a suitable teacher exists, to widen coverage at low cost.
3. **RL with verifiable rewards**, with a CISPO- or GSPO-type loss, filtering of groups without variance, a mixture of tasks of intermediate difficulty, and asynchronous generation with bounded staleness.
4. **Agentic RL** in sandboxed environments, with masked observations and hidden checks.
5. **Preference tuning** for tone and safety, by DPO or RL with a reward model or rubrics.
6. **Evaluation independent of the training reward**, with pass@k and human inspection of transcripts.

## What to watch

Several questions seem both open and important. How should credit be assigned over hundreds of turns? Can environments be generated automatically without inheriting the generator's mistakes? How can exploration be preserved while accuracy rises? How can an agent learn continually from its deployment, without forgetting or drifting? And do scaling laws like those of Chapter 13 hold for agentic tasks?

None of these is specific to language models. They are the questions from Chapter 1: partial feedback, delayed consequences, and data that depends on the policy.

> BACKGROUND
> The two halves of this book are converging. Agents that use language models meet long horizons, partial observability, reward shaping, curricula and opponents. Conversely, game-playing agents increasingly use pretrained models for knowledge, for writing code, and for exploration. Somebody who has debugged a football bot with collapsed entropy has seen the central failure of RLVR in miniature.
>
> To read a new paper in this field, apply the three questions from the preface. Where does the data come from: which policy, how stale, which environment? What is the learning target: verifier, judge, teacher, group mean or critic? What keeps the update stable: clip, KL, truncated weights, filtering? Then ask for the baseline, the compute, and pass@k.

## Summary

- Agentic RL is multi-turn and partially observable. Mask the environment's tokens, and expect credit assignment to matter again.
- Rubrics extend RL beyond verifiable tasks but remain learned proxies. Agents can attack their own tests.
- Asynchronous training trades staleness for throughput. Numerical mismatch between inference and training is a real source of error.
- On-policy distillation is DAgger for language models: dense feedback on the student's own states. Recent evidence favours OPD first, then RL.
- Whether RL extends the abilities of a model or sharpens them is disputed. Measure pass@k as well as pass@1.
