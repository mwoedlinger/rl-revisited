# GRPO and Reasoning Models

In January 2025, DeepSeek published R1 and showed that a language model can learn to reason at length from nothing more than the information whether its final answer was right. The algorithm was a simplification of PPO. This chapter develops GRPO from the policy gradient of Chapter 4, looks at what R1 did, and then goes through the successors, each of which repairs a specific flaw.

## Verifiable rewards

> INTUITION
> A learned judge can be flattered. An answer key cannot.

For mathematics, code and logic puzzles, correctness can be checked by a program: compare the final answer, run the unit tests, verify the proof. This gives [[reinforcement learning with verifiable rewards]] (RLVR), a name introduced with Tulu 3. The reward is typically binary, $r(x,y) \in \{0,1\}$, given for the whole answer.

Compared with a reward model, a verifier is cheap, does not degrade under optimisation in the way that Chapter 11 described, and allows training far from the starting model. For that reason, the KL penalty is often weakened or dropped. The verifier is not beyond exploitation, however: a model may guess, hard-code test cases, or reach the right result by faulty reasoning. And it says nothing about tasks without a checkable answer.

## From REINFORCE to GRPO

> INTUITION
> How good is this answer? Compared to what? The simplest comparison is with other answers that the same model gave to the same question.

Treat the whole answer as a single action. The policy gradient with baseline is

$$
\nabla_\theta J = \mathbb{E}\left[ \left( r(x,y) - b(x) \right) \nabla_\theta \log \pi_\theta(y \mid x) \right]
$$

The ideal baseline is the expected reward for the prompt, that is, the model's success rate on it. PPO trains a critic to predict it. But prompts can be sampled repeatedly, so we can simply measure it. Draw a group of $G$ answers $y_1, \dots, y_G$. The leave-one-out estimator, RLOO, uses the mean of the *other* answers:

$$
A_i^{\text{RLOO}} = r_i - \frac{1}{G-1} \sum_{j \ne i} r_j
$$

This baseline is independent of $y_i$, so the gradient is unbiased. Using the mean of the whole group, $\bar{r}$, instead changes little, because

$$
r_i - \bar{r} = \frac{G-1}{G}\, A_i^{\text{RLOO}}
$$

The two differ by a constant factor, which can be absorbed into the learning rate.

[[GRPO]] (Shao and colleagues, in DeepSeekMath, arXiv 2402.03300) additionally divides by the standard deviation of the group, and puts the result into PPO's clipped objective, with every token in an answer receiving the same advantage:

$$
\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G)}
$$

$$
J_{\text{GRPO}} = \mathbb{E}\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|y_i|} \sum_{t=1}^{|y_i|} \min\left( \rho_{i,t} \hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon) \hat{A}_i \right) \right] - \beta\, D_{\mathrm{KL}}
$$

where $\rho_{i,t}$ is the probability ratio of token $t$ in answer $i$, as in PPO.

```
for each step:
    sample prompts; for each, sample G answers from pi_old
    score each answer with the verifier
    A_i = (r_i - mean(r)) / (std(r) + eps), shared by all tokens of answer i
    for a few minibatches:
        ratio = exp(logp_new - logp_old) per token
        loss = -mean over tokens of min(ratio * A, clip(ratio) * A)  [+ beta * KL]
```

The critic is gone, and with it half of the memory for trained models and the hardest part of the tuning.

### A small demonstration

To see the group baseline at work, we trained a tiny model on a verifiable task. Given a target number, it emits six digits, and the reward is 1 if they add up to the target. At first it succeeds in about 1 per cent of cases. All variants see 256 samples per step.

![fig:grpo_curves] A toy verifiable task (mean over six seeds). Left: fraction of correct answers. Right: entropy of the policy. The version without a baseline peaks early, then loses ground.

With groups of eight, about 95 per cent of the answers were correct at the end, against 76 per cent without a baseline. Without one, every correct answer is reinforced and wrong ones are ignored, so the policy commits early to whatever worked first.

The runs also show the central weakness of the method. Entropy falls to nearly zero within 50 steps, and several runs with a group baseline settle at 92 or 84 per cent. The reason is instructive. There are twelve different targets, and these runs had lost one or two of them completely. Once all eight answers to a prompt are wrong, every advantage is zero, no gradient flows, and the prompt is never learned.

> KEY
> A group in which all answers are right, or all are wrong, teaches nothing. The learning signal is proportional to $p(1-p)$, where $p$ is the success rate. Choosing prompts of intermediate difficulty is therefore part of the algorithm.

## What R1 showed

> INTUITION
> If you only reward the destination, the traveller has to discover for themselves that it helps to look at the map again.

DeepSeek-R1-Zero (arXiv 2501.12948) applied GRPO to a base model without any supervised fine-tuning. The reward checked accuracy and format. During training, the average score on the AIME 2024 mathematics contest rose from 15.6 to 77.9 per cent. The answers became longer of their own accord, and the model began to check itself, go back, and try alternatives. Nobody had shown it how.

Some details are instructive:

- Each step used 32 questions with 16 answers each. The KL coefficient was only 0.001, and the reference model was replaced by the current policy every 400 steps, so the leash was long and moving.
- The clip range was 10, not 0.2. Clipping was thus practically switched off, with a small learning rate of $3 \times 10^{-6}$ and a single epoch taking its place.
- The authors avoided learned reward models for reasoning because of reward hacking, and report that rewarding intermediate steps with a process reward model did not work out at scale.

R1-Zero mixed languages and was hard to read. R1 itself therefore used a pipeline: a small set of curated "cold start" examples, RL for reasoning with a reward for consistent language, a round of supervised training on about 800,000 filtered samples, and a final RL stage for general helpfulness. The team then fine-tuned smaller open models on those samples. This distillation worked better for small models than training directly on human-written data.

One caveat came from Liu and colleagues (arXiv 2503.20783). They found signs of self-reflection in the base model before any RL. The "aha moment" was thus at least partly *amplified* by RL rather than created by it. We will come back to this question in Chapter 14.

## The flaws and their repairs

> INTUITION
> GRPO was designed for a mid-sized model and short answers. With ten thousand tokens per answer and mixture-of-experts models, each of its shortcuts shows up as a failure. The successors read like a list of repairs.

### Dividing by the length: Dr. GRPO

The factor $1/|y_i|$ averages over tokens within an answer. For wrong answers, whose advantage is negative, it means that a longer answer is punished less per token. The cheapest way to be wrong is to be wrong at length.

Dividing by the standard deviation is also questionable. For binary rewards, the standard deviation is $\sqrt{p(1-p)}$, so prompts that are very easy or very hard get extra weight. In the limit of large groups the update for a prompt becomes

$$
\frac{\nabla_\theta\, p}{\sqrt{p(1-p)}} = \nabla_\theta \left( 2 \arcsin \sqrt{p} \right)
$$

Instead of the success rate, GRPO thus maximises its arcsine transform, known in statistics as the variance-stabilising transform of the binomial. This is a different objective, though not necessarily a bad one.

**Dr. GRPO** (arXiv 2503.20783) removes both divisions and recovers the ordinary policy gradient. The authors report shorter answers at the same accuracy.

### Collapse and wasted samples: DAPO

**DAPO** (Yu and colleagues, arXiv 2503.14476) is a set of four modifications, tested one after another on Qwen2.5-32B.

- **Clip-higher.** With the usual clip of 0.2, a token of probability 0.9 may rise as far as it likes, while one of probability 0.01 is stopped at 0.012. Exploratory tokens are held down. DAPO raises only the upper bound, and entropy stays higher.
- **Dynamic sampling.** Discard groups in which all answers are right or all are wrong, and sample until the batch is full.
- **Token-level loss.** Average over all tokens in the batch, so that each token has equal weight, whatever the length of its answer.
- **Overlong handling.** Do not treat answers that are cut off at the length limit simply as wrong. Mask them, or apply a graded penalty for length.

In the paper's ablation, the AIME 2024 score rises from 30 with plain GRPO to 50 with everything combined. The largest single step, from 42 to 50, came from dynamic sampling.

### Ratios that accumulate noise: GSPO and CISPO

The importance ratio is meant to correct for the difference between the policy that generated the data and the one being trained. GRPO applies it per token. The Qwen team argues that this is a misuse: a ratio only corrects a distribution on average over many samples, and there is just one sample per position. What remains is noise, which builds up over long answers, and in their experience led to irreversible collapse, especially in mixture-of-experts models, where the routing can change between the two policies.

**GSPO** (Zheng and colleagues, arXiv 2507.18071) applies the principle that the unit of optimisation should match the unit of reward. It uses a single ratio per answer, normalised by length:

$$
s_i(\theta) = \left( \frac{\pi_\theta(y_i \mid x)}{\pi_{\text{old}}(y_i \mid x)} \right)^{1/|y_i|} = \exp\left( \frac{1}{|y_i|} \sum_t \log \rho_{i,t} \right)
$$

It clips whole answers instead of tokens. The length normalisation is essential, as Chapter 2 would lead us to expect:

![fig:ratio_length] Range of the importance ratio for a whole answer, if the log-ratio of each token fluctuates with standard deviation 0.05 (simulation). The full product becomes useless beyond a few hundred tokens. The normalised version stays close to 1.

The normalised quantity is the geometric mean of the token ratios. It is no longer a true importance weight, and works rather as a robust measure of how far an answer has drifted. Since it stays so close to 1, clip ranges must be much smaller than in PPO.

**CISPO** (in MiniMax-M1, arXiv 2506.13585) takes another way. In PPO, a clipped token contributes no gradient at all. MiniMax observed that this silences rare but important tokens. CISPO clips the *weight* rather than the objective, and keeps every token's gradient:

$$
J_{\text{CISPO}} = \mathbb{E}\left[ \sum_{i,t} \text{sg}\left( \text{clip}(\rho_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}) \right) \hat{A}_i \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) \right]
$$

where sg stops the gradient. This is REINFORCE with truncated importance weights, the same solution that V-trace found for games.

| Method | Changes | Failure addressed |
| --- | --- | --- |
| RLOO | Baseline from the other samples | Cost and quality of the critic |
| GRPO | Group mean and std, PPO clip | Same, at the scale of DeepSeek |
| Dr. GRPO | No length or std division | Growing length of wrong answers |
| DAPO | Higher upper clip, filtered groups, token-level loss | Entropy collapse, wasted samples |
| GSPO | Length-normalised ratio per answer | Unstable training, notably with MoE |
| CISPO | Clips the weight, not the objective | Silenced rare tokens |

## Does the choice matter?

> INTUITION
> When six recipes with different names reach similar results, the common ingredients deserve more attention than the differences.

Khatri and colleagues ("The Art of Scaling Reinforcement Learning Compute for LLMs", arXiv 2510.13786) spent more than 400,000 GPU-hours on this question. They fitted learning curves with a saturating function of the compute $C$:

$$
R(C) = R_0 + \frac{A - R_0}{1 + (C_{\text{mid}}/C)^B}
$$

Here $A$ is the asymptote, $B$ the scaling exponent, and $C_{\text{mid}}$ the compute at the midpoint. They conclude that loss aggregation, normalisation, curriculum and the off-policy algorithm mainly affect how *efficiently* the asymptote is reached, and hardly shift it, though complete recipes can differ in their asymptote. Their own recipe combines existing parts: a CISPO-type loss, asynchronous generation, filtering of groups without variance, and high-precision logits. Interestingly, it averages the loss per prompt, not per token as DAPO recommends. The details are not settled.

> PITFALL
> Compare algorithms at equal compute and after sufficient training. A variant that learns quickly may saturate early. And look at the baseline: many published gains over "GRPO" compare against an untuned version.

> BACKGROUND
> The line from REINFORCE to GRPO is a history of things removed. The critic went, then the KL penalty in many recipes, then in part the clip. What is left is REINFORCE with a good baseline, truncated importance weights and carefully selected prompts. Language models start with a strong policy, resets are free and episodes are one decision long, so most of PPO's machinery for difficult horizons was not needed.
>
> That changes when the model acts in an environment over many turns. Then horizons are long again, resets cost something, and credit assignment returns. That is the subject of the next chapter.

## Summary

- Verifiable rewards replace a learned judge by a program, and permit much stronger optimisation.
- GRPO replaces the critic by the average result of several answers to the same prompt. Up to a constant factor, its centred reward equals the unbiased leave-one-out estimator.
- Groups without variance carry no signal, and prompts can be lost for good.
- R1-Zero learned long, self-correcting reasoning from outcome rewards alone, with practically no clipping. The full R1 needed several further stages.
- Dr. GRPO, DAPO, GSPO and CISPO each repair a specific failure: length bias, entropy collapse, noisy ratios, silenced tokens.
- Large-scale comparisons suggest that these choices affect efficiency more than the final level.
