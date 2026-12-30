# Direct Preference Optimisation

RLHF with PPO needs a reward model, a critic, online sampling, and patience. In 2023, Rafailov and colleagues noticed that a little algebra makes most of it disappear. The result, DPO, is a classification loss that anyone who can fine-tune a model can run. This chapter derives it, looks at what its gradient actually does, and explains why it did not make reinforcement learning obsolete.

## The derivation

> INTUITION
> The optimal policy is determined by the reward. So the reward can equally be read off from the optimal policy. If every policy implicitly defines a reward function, we can fit that implicit reward to the preference data directly, and the policy comes along for free.

Start from the optimum of the previous chapter, $\pi^* = \pi_{\text{ref}} \exp(r/\beta) / Z$, and solve for the reward:

$$
r(x,y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)
$$

The normaliser $Z(x)$ is intractable. But the Bradley-Terry model only uses the difference between two rewards for the same prompt, and there it cancels:

$$
r(x,y_w) - r(x,y_l) = \beta \log \frac{\pi^*(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^*(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}
$$

Now replace $\pi^*$ by the model we are training, call the right-hand side the margin $m_\theta$, and insert it into the logistic loss of the reward model:

$$
L_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)}\left[ \log \sigma\left( m_\theta(x, y_w, y_l) \right) \right]
$$

That is all of [[DPO]] (arXiv 2305.18290). We are fitting a reward model that happens to be parametrised as a language model, and whose optimal policy is itself. There is no sampling, no critic and no reward model, only forward and backward passes on a fixed dataset.

```
for batch of (x, y_w, y_l):
    lp_w, lp_l   = sum of token log-probs under the model
    ref_w, ref_l = the same under the frozen reference (can be precomputed)
    margin = beta * ((lp_w - ref_w) - (lp_l - ref_l))
    loss = -log_sigmoid(margin).mean()
```

> KEY
> The derivation shows that the global optimum of DPO equals that of KL-regularised RLHF *if* the preference data covers all answers, the Bradley-Terry model holds, and the model class can represent the optimum. In practice the data covers a tiny part of the space of answers. The two methods then differ in what they do everywhere else.

## What the gradient does

> INTUITION
> DPO pulls on a pair of answers from both ends until they are far enough apart. It does not care where the pair ends up.

Differentiate the loss:

$$
\nabla_\theta L_{\text{DPO}} = -\beta\, \mathbb{E}\left[ \left( 1 - \sigma(m_\theta) \right) \left( \nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x) \right) \right]
$$

This looks like a policy gradient with two samples, with advantage $+1$ for the chosen and $-1$ for the rejected answer, scaled by how wrong the model still is about the pair. Pairs that are already well separated are ignored, as in logistic regression.

There is a crucial difference from REINFORCE. The answers were not sampled from the current policy. In a true policy gradient, pushing down a likely bad answer frees probability for the alternatives, and the next round of sampling reveals what they are. In DPO, nobody looks.

The following toy experiment shows what can happen. A policy over 300 possible answers is a softmax of linear scores, and in each preference pair, chosen and rejected answers share most of their features, just as two answers by the same model to the same prompt do.

![fig:dpo_drift] Change in log-probability of chosen and rejected answers during DPO in a toy model with 300 answers. The gap widens as intended, but the chosen answers become less likely too.

The margin grows steadily, as the loss demands. Yet the probability of the *chosen* answers falls as well, by a factor of about 20. Both move down, one faster than the other. The missing probability went to answers that appear in no pair and about which the data says nothing. When we repeated the experiment with pairs whose features were unrelated, the chosen answers still lost probability, though less.

The same effect is observed in real models, and is known as [[likelihood displacement]]. It is often harmless, but it can shift probability towards unwanted text. The diagnostic is simple: log the chosen and rejected log-probabilities separately, not only their difference.

> PITFALL
> A rising margin and a falling DPO loss are compatible with a deteriorating model. Always generate samples and evaluate them. Unlike in supervised learning, the loss here is not a proxy for quality.

## A family of variants

> INTUITION
> Each variant takes issue with one ingredient of the derivation: the logistic link, the need for pairs, the reference model, or the sum over tokens.

**IPO** (arXiv 2310.12036) objects to the logistic loss. If the data says that $y_w$ always beats $y_l$, the best margin under the logistic loss is infinite, and the KL penalty loses its effect. IPO regresses the unscaled log-ratio difference $h_\theta = m_\theta / \beta$ to a finite target:

$$
L_{\text{IPO}} = \mathbb{E}\left[ \left( h_\theta - \frac{1}{2\beta} \right)^2 \right]
$$

**KTO** (arXiv 2402.01306) objects to pairs. It learns from single answers labelled good or bad, which is the kind of data that products collect with a thumbs-up button.

**SimPO** (arXiv 2405.14734) drops the reference model, and uses the average log-probability per token as the implicit reward, with a target margin. Averaging removes DPO's bias towards longer answers, and matches the way in which models are decoded.

**ORPO** (arXiv 2403.07691) merges SFT and preference tuning into one stage by adding an odds-ratio penalty for the rejected answer to the ordinary SFT loss.

| Method | Data | Reference model | Main change |
| --- | --- | --- | --- |
| DPO | Pairs | Yes | Baseline |
| IPO | Pairs | Yes | Finite target margin |
| KTO | Single labelled answers | Yes | No pairs needed |
| SimPO | Pairs | No | Length-normalised log-probability |
| ORPO | Pairs | No | Combined with SFT |

Published comparisons between these methods disagree with one another, and depend heavily on data, tuning and the judge. The quality of the pairs usually matters more than the choice of the loss.

## Where offline preference learning falls short

> INTUITION
> You can improve at chess by studying which of two moves was better in other people's games. At some point you have to play your own, because your mistakes are not theirs.

The distinction between on-policy and off-policy, familiar from Part I, explains most of the practical limits of DPO.

- **Coverage.** The data comes from some other model or an earlier version. As the policy moves, the pairs describe answers that it no longer gives. Xu and colleagues ("Is DPO Superior to PPO for LLM Alignment?", arXiv 2404.10719) show that any solution found by PPO that exploits the reward model can also be found by DPO, and that DPO may additionally exploit answers outside the distribution of the data. They found that well-tuned PPO surpassed DPO across their test beds, including code competitions, and that DPO is sensitive to the distribution shift between the model and the preference data.
- **No new information.** Offline data can only sort behaviours it contains. RL can discover an approach that no labeller has seen.
- **Relative signals only.** If both answers are wrong, DPO still promotes the one that is less wrong.

A natural fix is to make DPO iterative. Sample pairs from the current model, have them labelled by a reward model or judge, take some DPO steps, and repeat. This [[online DPO]] recovers much of the benefit of RL, and at the same time becomes RL: it has a sampler, a reward and a policy update, and differs from REINFORCE only in the shape of the loss.

> KEY
> The important axis is not DPO against PPO. It is offline against online. Fresh samples from the current policy are worth more than the choice of loss function.

When is DPO the right tool? When you have good preference data close to your model's own distribution, limited infrastructure, and the aim is a change in style, tone or safety behaviour rather than new problem-solving ability. It is also useful as one stage among several, for instance between SFT and RL, as in Tulu 3 (arXiv 2411.15124).

> BACKGROUND
> DPO is an instance of a general pattern. Whenever a KL-regularised problem has an exponential-tilt solution, you can either approach the solution by sampling or invert the relationship and fit it. Advantage-weighted regression (AWR) in offline RL takes the first few steps in the same direction: it fits the policy to $\pi_{\text{ref}} \exp(A/\beta)$ by weighted maximum likelihood.
>
> The connection to noise-contrastive estimation is worth noticing too. DPO distinguishes a preferred sample from a dispreferred one through a density ratio. If you have worked with contrastive representation learning, you will recognise the need for hard negatives: pairs that are trivially easy to distinguish teach nothing.

## Summary

- Inverting the optimal-policy formula expresses the reward through the policy. In pairwise comparisons the partition function cancels, leaving a logistic loss.
- DPO is equivalent to KL-regularised RLHF only under full coverage and ideal conditions.
- Its gradient controls the difference between two answers, not their absolute probability. Both can fall. Monitor them separately.
- IPO, KTO, SimPO and ORPO each change one assumption. Data quality usually matters more.
- Offline preference learning cannot correct mistakes that are absent from its data. Online sampling can.
