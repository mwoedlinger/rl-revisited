# Learning from Human Feedback

A pretrained language model imitates its training data, which contains good answers, bad answers, and answers to different questions. We would like to select among the behaviours it already knows. No formula tells us what a helpful answer is, but people can recognise one. This chapter shows how that recognition becomes a reward, and what happens when you optimise it.

## The language model as a policy

> INTUITION
> Writing an answer is a game with one player. Each move adds a token. The board is the text so far. The score comes at the end.

The mapping to an MDP is direct. The state is the prompt $x$ with the tokens generated so far, $s_t = (x, y_{<t})$. The action is the next token, from a vocabulary of around 100,000. The transition is deterministic: append the token. The policy is the model itself, $\pi_\theta(y_t \mid x, y_{<t})$, and the reward $r(x,y)$ arrives after the last token.

Several features of this game are unusual, and each has shaped the algorithms.

- **The policy starts out excellent.** Pretraining solves exploration. RL here refines a policy rather than finding one.
- **The dynamics are known and trivial.** All uncertainty is in the policy's own sampling.
- **Resets are free.** You can sample as many answers to the same prompt as you like.
- **One decision or thousands?** You may treat the whole answer as a single action, a contextual bandit, or each token as an action. Since the reward comes only at the end and $\gamma = 1$, both views give the same policy gradient.
- **The reward is learned or approximate**, and that is where most of the trouble lies.

## Three steps to a preference-tuned model

> INTUITION
> It is hard to write a perfect answer, and hard to give an answer a consistent mark out of ten. It is easy to say which of two answers is better.

![fig:rlhf_pipeline] The classic RLHF pipeline. The supervised model serves as the starting point, as the source of samples for comparison, and as the anchor for the KL penalty.

**Step 1: supervised fine-tuning (SFT).** Train on demonstrations of good answers. This is behaviour cloning, with the compounding-error problem of Chapter 8, though pretraining makes it mild.

**Step 2: reward model.** Collect pairs of answers and ask people which is better. Fit a scalar function $r_\psi(x,y)$, usually a language model with a scalar head, under the [[Bradley-Terry]] model, which is the same logistic model as Elo in Chapter 9:

$$
P(y_w \succ y_l \mid x) = \sigma\left( r_\psi(x,y_w) - r_\psi(x,y_l) \right)
$$

$$
L(\psi) = -\mathbb{E}\left[ \log \sigma\left( r_\psi(x,y_w) - r_\psi(x,y_l) \right) \right]
$$

Only differences matter, so the reward is determined up to a constant for each prompt. Scores for different prompts are not comparable without further assumptions.

**Step 3: reinforcement learning.** Optimise the policy against the reward model while staying close to the SFT model.

InstructGPT (Ouyang and colleagues, arXiv 2203.02155) established this recipe with a team of about 40 labellers. Its best-known result is that people preferred the outputs of the 1.3-billion-parameter tuned model to those of the 175-billion-parameter GPT-3. The knowledge was already there. Post-training made it accessible.

## The regularised objective

> INTUITION
> The reward model has only seen answers that resemble those of the SFT model. Its opinion on very different text is a guess. The KL penalty is a leash that keeps the policy where the reward model knows what it is talking about.

The objective is

$$
J(\pi) = \mathbb{E}_{x,\, y \sim \pi}\left[ r(x,y) \right] - \beta\, \mathbb{E}_x\left[ D_{\mathrm{KL}}\left( \pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x) \right) \right]
$$

For a single prompt, we can solve it exactly over all distributions. Write out the KL and collect terms:

$$
J(\pi) = \sum_y \pi(y) \left[ r(y) - \beta \log \frac{\pi(y)}{\pi_{\text{ref}}(y)} \right]
$$

Define the candidate

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, \exp\left( r(x,y)/\beta \right)
$$

with normaliser $Z(x) = \mathbb{E}_{y \sim \pi_{\text{ref}}}[\exp(r(x,y)/\beta)]$. Then $r(y) = \beta \log (\pi^*(y)/\pi_{\text{ref}}(y)) + \beta \log Z$, and substituting gives

$$
J(\pi) = \beta \log Z(x) - \beta\, D_{\mathrm{KL}}\left( \pi \,\|\, \pi^* \right)
$$

The KL divergence is non-negative and vanishes only at $\pi = \pi^*$. So $\pi^*$ is the unique optimum. It is the reference model, reweighted by exponentiated reward: the SAC policy of Chapter 6 with $\pi_{\text{ref}}$ in place of a uniform prior. A Bayesian will read it as a posterior, with $\pi_{\text{ref}}$ as the prior and $\exp(r/\beta)$ as the likelihood.

> KEY
> We already know the optimal policy in closed form. We just cannot sample from it, because $Z(x)$ sums over all possible texts. PPO approaches $\pi^*$ by reinforcement learning. DPO, in the next chapter, uses the closed form to avoid reinforcement learning altogether.

Note the direction of the KL divergence. With $\pi$ first, the penalty is severe where the policy puts mass and the reference has almost none, so the policy cannot invent text that the reference finds implausible. It is free to drop things that the reference would do. Loss of diversity is therefore built into the objective.

## PPO for language models

> INTUITION
> It is the PPO of Chapter 5 with four large networks and a very short list of environments.

For training, the KL penalty is distributed over tokens. Each token receives the reward

$$
r_t = -\beta \left( \log \pi_\theta(y_t \mid x, y_{<t}) - \log \pi_{\text{ref}}(y_t \mid x, y_{<t}) \right)
$$

and the last token additionally receives $r_\psi(x,y)$. A critic estimates the value of each prefix, GAE yields token-level advantages, and the clipped objective updates the policy.

This requires four models: the policy, the reference, the reward model, and the critic, two of them trained. The systems problem, orchestrating fast generation with large-scale training, is often harder than the learning problem.

The critic is the weakest part. It is as large as the policy, and must predict the final reward from half an answer, which is often not possible. Ahmadian and colleagues ("Back to Basics", arXiv 2402.14740) tested how much of PPO is needed here. Because the policy starts strong and updates are small, they found that the reduction of variance by bootstrapping is not worth its bias. $\lambda = 1$ performed best, and clipping was seldom active. Plain REINFORCE, with a baseline from several samples, outperformed PPO in their experiments. That observation leads directly to GRPO (Chapter 13).

## Goodhart's law with a learned reward

> INTUITION
> If you grade essays by length, essays become long. A reward model is a proxy that was accurate on ordinary answers. Optimisation searches for the extraordinary ones, where the proxy and the truth part company.

We can reproduce the effect in a toy model where everything can be computed exactly. Take 4,000 possible answers with a true quality, and a proxy reward equal to the quality plus heavy-tailed noise. For each value of $\beta$, compute the optimal policy $\pi^*$ for the proxy.

![fig:overopt] Reward over-optimisation in an exactly solvable toy model (mean of 200 random draws). The proxy reward keeps rising with distance from the reference, while the true reward peaks and then declines.

At first, answers with a high proxy score are good answers. Later, the policy concentrates on the few whose *errors* were largest. The heavy tail of the noise matters here: with Gaussian errors of moderate size, the true reward would level off rather than fall.

Gao, Schulman and Hilton (arXiv 2210.10760) measured this for real models, with a large "gold" reward model in the role of the human. With $d = \sqrt{D_{\mathrm{KL}}(\pi \,\|\, \pi_{\text{ref}})}$, they found that the gold reward follows simple laws, for best-of-n sampling and for RL respectively:

$$
R_{\text{BoN}}(d) = d\left( \alpha_{\text{BoN}} - \beta_{\text{BoN}}\, d \right)
$$

$$
R_{\text{RL}}(d) = d\left( \alpha_{\text{RL}} - \beta_{\text{RL}} \log d \right)
$$

The coefficients vary smoothly with the size of the reward model. Larger reward models can be optimised further before the decline.

[[Best-of-n]], which samples $n$ answers and keeps the one with the highest reward, is worth knowing in its own right. It needs no training, and its KL divergence from the reference is only about $\log n - (n-1)/n$, so $n = 16$ costs less than 2 nats. It is a strong baseline for judging whether an RL run achieved anything.

Typical forms of [[reward hacking]] in language models are:

- **Length and formatting.** Raters slightly prefer longer, structured answers, and the policy exaggerates this.
- **Sycophancy.** Agreeing with the user earns better ratings than correcting them.
- **Confident tone.** Hedging is penalised even when it is appropriate.
- **Tampering with the test** in coding tasks, such as special-casing the test inputs (Chapter 14).

Counter-measures include the KL penalty, early stopping on human or gold evaluation, ensembles of reward models, explicit length control, and periodically collecting new comparisons on the current policy's answers. The last is the most effective, since it repairs the proxy exactly where the policy now is. It is DAgger applied to the reward.

## Where the feedback comes from

Human comparisons are slow, expensive and noisy. [[Constitutional AI]] (Bai and colleagues, arXiv 2212.08073) replaces many of them with judgements made by a model following a written list of principles. This is reinforcement learning from AI feedback (RLAIF). Today, judging by models is common, often guided by rubrics written for the specific prompt (Chapter 14).

Whoever gives it, preference feedback has a limit: raters judge how an answer looks. For difficult questions, a convincing wrong answer and a right one can look the same. Where correctness can be checked mechanically, there is a better signal, and that led to the developments in Chapter 13.

> BACKGROUND
> Learning rewards from comparisons goes back to Christiano and colleagues (2017), who taught a simulated robot to do backflips with about 900 comparisons. Applications to summarisation followed (Stiennon and colleagues, arXiv 2009.01325), and then InstructGPT.
>
> A philosophical gap remains. Bradley-Terry assumes one consistent scale of quality, but preferences differ between people and can be cyclic, as in Chapter 9. The average of many raters is not the preference of any one of them. Whose preferences are being learned is a question that no algorithm answers.

## Summary

- Text generation is an MDP with trivial dynamics, a strong initial policy, free resets, and a terminal reward.
- Reward models are fitted to pairwise comparisons by logistic regression on reward differences.
- The KL-regularised objective has a closed-form optimum, $\pi^* \propto \pi_{\text{ref}} \exp(r/\beta)$.
- PPO works for language models, but its critic is expensive and hard to train. Simpler estimators often do as well.
- Optimising a proxy raises the true reward at first, then lowers it. Watch the KL divergence and evaluate independently of the reward model.
- Best-of-n is a strong baseline that needs no training.
