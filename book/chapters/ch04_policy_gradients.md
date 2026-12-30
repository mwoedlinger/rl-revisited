# Policy Gradients

Value-based methods learn what things are worth and derive behaviour from that. Policy gradient methods skip the detour and adjust behaviour directly. This chapter derives the gradient in full, then spends most of its length on the real issue, which is variance. Everything in Chapters 5 and 11 to 14 is built on these few pages.

## The policy gradient theorem

> INTUITION
> Try something. If it went better than expected, make it more likely. If it went worse, make it less likely. The mathematics only makes this precise, and tells us that "how much more likely" is measured in log-probability.

We want the gradient of $J(\theta) = \mathbb{E}_{\tau \sim p_\theta}[R(\tau)]$, where $R(\tau)$ is the return of the trajectory. The difficulty is that $\theta$ appears in the distribution we sample from, not in the quantity we average. The way out is the [[log-derivative trick]], $\nabla p = p\, \nabla \log p$:

$$
\nabla_\theta J = \int \nabla_\theta p_\theta(\tau)\, R(\tau)\, d\tau = \mathbb{E}_{\tau \sim p_\theta}\left[ \nabla_\theta \log p_\theta(\tau)\, R(\tau) \right]
$$

Now use the factorisation from Chapter 1. The logarithm turns the product into a sum, and the initial distribution and the dynamics do not depend on $\theta$, so they vanish:

$$
\nabla_\theta \log p_\theta(\tau) = \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)
$$

We can therefore differentiate the expected return through an unknown, even non-differentiable, environment. All we need is samples and the gradient of our own policy.

Next, an action cannot influence rewards that came before it. Formally, for $k<t$ the reward $r_k$ is fixed given $s_t$, and

$$
\mathbb{E}_{a \sim \pi_\theta}\left[ \nabla_\theta \log \pi_\theta(a \mid s) \right] = \nabla_\theta \sum_a \pi_\theta(a \mid s) = \nabla_\theta 1 = 0
$$

so the cross terms average to zero. Dropping them leaves the return from $t$ onwards, and taking the conditional expectation gives the [[policy gradient theorem]]:

$$
\nabla_\theta J = \mathbb{E}_{\pi_\theta}\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, Q^{\pi}(s_t, a_t) \right]
$$

Strictly, with discounting each term should carry a factor $\gamma^t$. Nearly all implementations drop it, since otherwise late states would hardly be trained. What they compute is then not exactly the gradient of any discounted objective, but it works better.

Replacing $Q^\pi$ by the sampled return $G_t$ gives [[REINFORCE]] (Williams, 1992).

> KEY
> For a softmax or language model policy, $\nabla \log \pi(a \mid s)$ is exactly the gradient of the cross-entropy loss with $a$ as the label. The policy gradient is supervised learning on your own samples, weighted by how well they turned out. Imitation learning is the special case in which every weight is 1 and the samples come from an expert.

## Baselines: the same mean with less noise

> INTUITION
> Suppose every action in a game earns between 1,000 and 1,010 points. Raw REINFORCE pushes up the probability of everything it tries, strongly, and relies on the differences to cancel out over time. Subtract 1,005 first, and good actions go up while bad ones go down at once.

Since the score function has zero mean, we may subtract any function $b(s)$ that does not depend on the action:

$$
\mathbb{E}_{a \sim \pi}\left[ \nabla_\theta \log \pi_\theta(a \mid s)\, b(s) \right] = b(s) \cdot 0 = 0
$$

The gradient's expectation is unchanged, but its variance can change enormously.

![fig:pg_variance] A three-armed bandit with mean rewards of 10, 11 and 12 and a uniform policy. The mean of the gradient estimate does not depend on the baseline. Its standard deviation falls from 9.0 with no baseline to 0.94 at the average reward.

A tenfold reduction in standard deviation is worth a hundredfold increase in samples. That is the most valuable subtraction in the field.

The variance-minimising baseline is an average of returns weighted by the squared score. In practice everyone uses the state value $V^\pi(s)$, which is near-optimal and easy to learn. The weight then becomes the advantage:

$$
\nabla_\theta J = \mathbb{E}_{\pi_\theta}\left[ \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t)\, A^{\pi}(s_t, a_t) \right]
$$

There are other ways to obtain a baseline. If you can draw several independent samples from the same state, the mean outcome of the other samples works too, and needs no learned value function. With one starting state and complete answers, that is the idea behind RLOO and GRPO (Chapter 13). Games rarely let you reset to the same state many times, whereas prompts always do. That is a large part of why language models went back to simple baselines.

## Actor-critic and generalised advantage estimation

> INTUITION
> The critic's job is to say how surprised we should be. The question is how long to look at real rewards before trusting the critic's opinion of the rest.

A method that learns a policy (the actor) together with a value function (the critic) is called [[actor-critic]]. The critic is trained by regression on returns. The actor needs advantages, and the TD error provides one. If $V = V^\pi$, then

$$
\mathbb{E}\left[ \delta_t \mid s_t, a_t \right] = \mathbb{E}\left[ r_t + \gamma V^\pi(s_{t+1}) \right] - V^\pi(s_t) = A^\pi(s_t, a_t)
$$

A single TD error is a low-variance estimate of the advantage, but it inherits every error of the critic. The Monte Carlo alternative $G_t - V(s_t)$ has no such bias in the gradient, but is noisy. We met this trade-off in Chapter 2, and the solution is the same. [[Generalised advantage estimation]] (GAE, Schulman and colleagues, arXiv 1506.02438) uses the λ-return formula:

$$
\hat{A}_t = \sum_{k \ge 0} (\gamma\lambda)^k\, \delta_{t+k}
$$

It is computed with one backward pass, $\hat{A}_t = \delta_t + \gamma\lambda \hat{A}_{t+1}$, resetting at episode ends.

![fig:gae] Bias and standard deviation of the GAE estimate of the advantage gap between two actions, on a 21-state chain with an imperfect critic. Towards λ = 1 the critic's errors cancel but noise grows.

In this example, moving from $\lambda = 1$ to $\lambda = 0.95$ cuts the noise from 0.40 to 0.15, at the price of a small bias. That is why 0.95 is a common default. Lower it when the critic is accurate and rewards are noisy. Raise it when the critic is unreliable, for instance early in training or with sparse rewards.

> NOTE
> $\gamma$ and $\lambda$ both shorten the horizon but are not interchangeable. $\gamma$ defines which problem you solve, and introduces bias even with a perfect critic. $\lambda$ only defines how you estimate, and with a perfect critic introduces no bias at all.

## Entropy, collapse and the shape of the landscape

> INTUITION
> A policy gradient can only learn about actions it samples. Once an action's probability is close to zero, it is almost never tried, so nothing can rescue it. Premature certainty is hard to reverse.

For a softmax policy over discrete actions with logits $z$, the exact gradient for one state is

$$
\frac{\partial J}{\partial z_a} = \pi(a)\, A(a)
$$

The factor $\pi(a)$ matters. An excellent action with probability $10^{-4}$ receives almost no push, even in expectation. Learning is slowest exactly where the policy is most wrong. Two remedies are common.

The first is an [[entropy bonus]], adding $c_H\, \mathcal{H}(\pi(\cdot \mid s))$ to the objective. It keeps probabilities away from zero.

The second is the [[natural gradient]], which measures step size by how much the policy's distribution changes rather than by how much its parameters change. It preconditions with the inverse Fisher matrix, $F^{-1} \nabla J$. For the softmax this cancels the troublesome factor, and the logits move in proportion to the advantage itself, $\Delta z_a \propto A(a)$. This is an exponential reweighting of the policy:

$$
\pi_{\text{new}}(a \mid s) \propto \pi(a \mid s)\, \exp\!\left( \eta\, A(s,a) \right)
$$

The same form will appear three more times: as the trust-region solution in Chapter 5, as soft policy improvement in SAC in Chapter 6, and as the optimal KL-regularised language model in Chapters 11 and 12, where it leads directly to DPO.

> EXAMPLE
> With action probabilities of 0.98 and 0.02 and advantages of -0.02 and +0.98, the vanilla gradient on the two logits is about -0.02 and +0.02. The natural gradient step is proportional to the advantages themselves, -0.02 and +0.98. It moves decisively towards the better action, where the vanilla gradient creeps.

## Parametrising the policy

> INTUITION
> The gradient formula only needs two things from a policy: that we can sample from it, and that we can compute the log-probability of the sample. Anything with those two properties can be trained this way.

For **discrete actions**, the network outputs logits. Illegal moves are handled by [[action masking]]: set their logits to minus infinity before the softmax, both when acting and when computing log-probabilities in the update. Masking only during acting is a classic bug, because the gradient then refers to a different distribution from the one that was sampled. Penalising illegal moves through the reward is much slower than masking them.

For **several simultaneous actions**, use one output head per component and add up the log-probabilities. This assumes the components are independent given the state. If they are not, for example when the kick direction only matters if you kick, sample them in sequence and feed each choice into the next head. Language models are the extreme case of this autoregressive approach: a long action is sampled one token at a time, and

$$
\log \pi(y \mid x) = \sum_{t} \log \pi(y_t \mid x, y_{<t})
$$

For **continuous actions**, the usual choice is a Gaussian whose mean comes from the network and whose log standard deviation is a learned parameter. The gradient with respect to the mean,

$$
\nabla_\mu \log \pi(a \mid s) = \frac{a - \mu}{\sigma^2}
$$

says to move the mean towards samples that did well. Its magnitude grows as $\sigma$ shrinks, so a policy that becomes nearly deterministic also becomes unstable to train. When actions are bounded, squash samples through a tanh and correct the density, or simply discretise each dimension into a handful of bins. Discretised policies work surprisingly well with PPO, and they can represent several distinct good actions, which a single Gaussian cannot.

> PITFALL
> The critic shares its fate with the actor. If they share a network body, the scale of the value loss decides who controls the features. Unnormalised returns in the hundreds will drown the policy gradient. Normalise the value targets, or keep the networks separate, before tuning anything else.

## Putting it together

The advantage actor-critic loop, A2C, is the skeleton of everything that follows:

```
run N parallel environments for T steps with policy pi
compute TD errors d_t = r_t + gamma * V(s_{t+1}) - V(s_t)
compute advantages backwards: A_t = d_t + gamma * lambda * A_{t+1}
value targets: R_t = A_t + V(s_t)
one gradient step on
    -mean( log pi(a_t|s_t) * A_t )        # policy
    + c_v * mean( (V(s_t) - R_t)^2 )      # critic
    - c_H * mean( entropy(pi(.|s_t)) )    # exploration
discard the data and repeat
```

The last line is painful. We gathered $N \times T$ transitions, took one step, and threw them away. We cannot simply take more steps, because after the first one the data no longer comes from the current policy. Chapter 5 is about how to take several steps without fooling ourselves.

> BACKGROUND
> The score function estimator is much older than RL, and is also used in variational inference and discrete latent-variable models. When the objective is differentiable with respect to the sample, the reparameterisation trick, familiar from VAEs, usually has far lower variance. SAC uses it to push gradients through a learned critic.
>
> Evolution strategies are a relative: they perturb parameters rather than actions, treat the episode as a black box, and parallelise extremely well. For small policies in cheap games they remain a respectable baseline.

## Summary

- The log-derivative trick yields a gradient that needs no model: $\nabla J = \mathbb{E}[\sum_t \nabla \log \pi(a_t \mid s_t)\, A(s_t,a_t)]$.
- It is weighted cross-entropy on your own samples.
- Subtracting an action-independent baseline leaves the mean unchanged and can cut variance by orders of magnitude.
- GAE is the λ-return applied to advantages. $\lambda \approx 0.95$ is a common compromise.
- Vanilla softmax gradients vanish for unlikely actions. Entropy bonuses and natural gradients counteract this.
- The natural gradient step is an exponential tilt, $\pi \exp(\eta A)$, a form that recurs throughout the book.
