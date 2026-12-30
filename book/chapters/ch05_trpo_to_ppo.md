# From Trust Regions to PPO

PPO is the default algorithm of modern reinforcement learning. It trained Dota and football agents, robot locomotion policies, and the first instruction-following language models. Its core is one line of code, but the reasons behind that line take a chapter. We want to reuse data for several gradient steps, and need to know how far we may go before the data stops being informative.

## How far can we trust old data?

> INTUITION
> You have a map drawn from where you stand. It is accurate nearby and increasingly fictional further out. Walk confidently within its range, then stop and draw a new one.

Let $\pi$ be the policy that collected the data and $\pi'$ the one we would like to evaluate. How do their returns compare? There is an exact answer, the [[performance difference lemma]]:

$$
J(\pi') - J(\pi) = \mathbb{E}_{\tau \sim \pi'}\left[ \sum_t \gamma^t A^\pi(s_t, a_t) \right]
$$

The proof is a telescoping sum. Write the advantage as $A^\pi(s_t,a_t) = \mathbb{E}[r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)]$. When summed with discounts along a trajectory of $\pi'$, all value terms cancel except the first, leaving

$$
\mathbb{E}_{\tau \sim \pi'}\left[ \sum_t \gamma^t r_t \right] - \mathbb{E}_{s_0}\left[ V^\pi(s_0) \right] = J(\pi') - J(\pi)
$$

So the new policy is better exactly when it picks actions that have positive advantage under the old policy, on average over the states that the new policy visits. That last condition is the problem: we do not have samples of those states.

The remedy is an approximation. Use the states visited by the old policy, and correct only the actions with an importance weight:

$$
L_\pi(\pi') = \mathbb{E}_{s, a \sim \pi}\left[ \frac{\pi'(a \mid s)}{\pi(a \mid s)}\, A^\pi(s,a) \right]
$$

This is the [[surrogate objective]]. At $\pi' = \pi$ its gradient is exactly the policy gradient, since $\nabla \pi' / \pi = \nabla \log \pi'$ at that point. Further away it becomes wrong, because it ignores the change in the state distribution. How wrong can be bounded (Schulman and colleagues, 2015):

$$
J(\pi') - J(\pi) \ge \frac{1}{1-\gamma} L_\pi(\pi') - C \max_s D_{\mathrm{KL}}\left( \pi(\cdot \mid s) \,\|\, \pi'(\cdot \mid s) \right)
$$

$$
C = \frac{4 \gamma\, \max_{s,a} |A^\pi(s,a)|}{(1-\gamma)^2}
$$

Here the expectation in $L_\pi$ is over the normalised discounted state distribution. The factor $(1-\gamma)^{-2}$ shows the mechanism: a small change per step compounds over the horizon.

> KEY
> The right measure of step size is how much the behaviour changes, not how much the parameters change. A step that is tiny in weight space can flip a policy, and a large one can leave it untouched.

If we maximise this lower bound at every step, the policy improves monotonically. The theoretical constant is far too pessimistic to use, so in practice we replace the penalty with something we can tune.

## TRPO: the constrained problem

> INTUITION
> Instead of asking how much to pay for moving away, set a fixed budget and spend it as well as possible.

[[TRPO]] maximises the surrogate subject to a limit on the average KL divergence:

$$
\max_{\theta'} L_{\theta}(\theta') \quad \text{subject to} \quad \mathbb{E}_s\left[ D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\theta'}) \right] \le \delta
$$

Expand the objective to first order, with gradient $g$. The KL divergence has zero value and zero gradient at $\theta' = \theta$, so expand it to second order. Its Hessian there is the Fisher matrix $F$. With a Lagrange multiplier the solution is

$$
\theta' = \theta + \sqrt{\frac{2\delta}{g^\top F^{-1} g}}\; F^{-1} g
$$

This is the natural gradient of Chapter 4 with a step size derived from the KL budget. TRPO computes $F^{-1}g$ by conjugate gradients and follows with a line search.

We can also solve the problem without parameters. Maximising the surrogate with a KL penalty of weight $1/\eta$, over all distributions, gives $\pi' \propto \pi \exp(\eta A^\pi)$ when the KL is taken from new to old. That is the exponential tilt again. Methods that fit this target directly, such as MPO and AWR, are close cousins of PPO.

TRPO works, but second-order machinery is awkward with large networks, shared parameters and distributed training. PPO asks how much of the benefit survives if we use only first-order optimisation.

## PPO: clip and carry on

> INTUITION
> Let the optimiser increase the probability of good actions, but stop paying it once the probability has changed by 20 per cent. An optimiser with no incentive to go further mostly will not.

Let $r_t(\theta) = \pi_\theta(a_t \mid s_t) / \pi_{\text{old}}(a_t \mid s_t)$ be the probability ratio. [[PPO]] (Schulman and colleagues, arXiv 1707.06347) maximises

$$
L^{\text{CLIP}}(\theta) = \mathbb{E}_t\left[ \min\left( r_t \hat{A}_t,\; \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\, \hat{A}_t \right) \right]
$$

![fig:ppo_clip] The contribution of one sample to the PPO objective, with ε = 0.2. The dot marks the starting point, where the ratio is 1. The objective goes flat only in the direction of improvement.

Consider the two cases in the figure. For a good action, the objective rises until the ratio reaches $1+\varepsilon$ and is then flat. For a bad action, reducing its probability helps until the ratio is $1-\varepsilon$, and then no more.

The minimum makes the clipping one-sided, and that matters. Suppose a good action has, through the side effects of other updates, become less likely, so that its ratio is below $1-\varepsilon$. The gradient is still active there and pulls it back. Clipping removes the incentive to go too far in the profitable direction, never the incentive to correct a mistake.

> PITFALL
> Clipping does not enforce a trust region. Once a sample is clipped, its gradient is zero, which is not a restoring force. Other samples, momentum, and shared parameters can carry the ratio well beyond the clip range. This is why careful implementations also monitor the KL divergence and stop the epoch early when it exceeds a threshold such as 0.02.

### Does the clip matter?

We trained three agents on CartPole with the same networks, learning rate and amount of data. One takes a single pass over each batch. The second takes ten passes over the unclipped surrogate. The third takes ten passes with clipping.

![fig:ppo_curves] CartPole with eight random seeds each. Left: mean episode length, with shaded min-max range for the one-epoch and PPO agents. Right: median KL divergence between the policies before and after each update.

All eight PPO runs ended at the maximum of 500 steps. The single-pass agent averaged 275 at the end of the budget, because it extracted less from the same data and suffered occasional setbacks. The agent without clipping learned quickly at first and then fell back to an average of 165, with two of the eight seeds collapsing to about 10 steps, which is worse than random. One seed did reach the maximum, so the failure is a matter of risk, not certainty. Its KL divergence per update was more than a hundred times that of PPO.

This is the non-stationarity problem of Chapter 1 made visible: a policy update that is too large produces bad data, from which recovery is difficult.

## The algorithm, and the details that decide results

> INTUITION
> PPO as described in a paper and PPO as it performs in benchmarks are different algorithms. The difference is a list of small choices, few of them mentioned in the main text.

```
loop:
    collect T steps from N parallel environments with pi_old
    compute GAE advantages A and value targets R
    for epoch in 1..K:
        for minibatch in shuffle(data):
            normalise A within the minibatch
            ratio = exp(logp_new - logp_old)
            policy_loss = -mean(min(ratio * A, clip(ratio, 1-eps, 1+eps) * A))
            loss = policy_loss + c_v * value_loss - c_H * entropy
            clip gradient norm, take an Adam step
        stop early if approx_KL > target
    pi_old = pi_new
```

Engstrom and colleagues ("Implementation Matters", arXiv 2005.12729) compared PPO and TRPO with and without such "code-level optimisations". They found that these details, rather than the clipped objective, were responsible for most of PPO's gain over TRPO. The important ones are:

- **Advantage normalisation** to zero mean and unit variance per batch. This makes the learning rate independent of the reward scale.
- **Observation normalisation** with running statistics, and clipping of extreme values.
- **Reward or value scaling** so the critic's targets are of order one.
- **Orthogonal initialisation** with a very small gain (0.01) for the policy's last layer, so the initial policy is close to uniform.
- **Learning rate annealing** to zero over training.
- **Global gradient norm clipping**, typically at 0.5.
- **Adam's epsilon** at $10^{-5}$ rather than $10^{-8}$.
- **Correct handling of time limits**, as discussed in Chapter 2.

Reasonable starting values are below. They work across a wide range of games.

| Setting | Start with | Change it when |
| --- | --- | --- |
| Discount | 0.99 to 0.999 | The horizon is longer than 1/(1 - discount) |
| GAE lambda | 0.95 | The critic is poor (raise) or noise is high (lower) |
| Clip range | 0.2 | Updates are unstable (lower to 0.1) |
| Epochs per batch | 3 to 10 | KL is too high (lower) |
| Batch size | 4k to 64k or more | Rewards are sparse or noisy (raise) |
| Learning rate | 3e-4, annealed | KL far from about 0.01 |
| Entropy coefficient | 0.0 to 0.01 | Entropy collapses early (raise) |

### What to watch

Four diagnostics tell you most of what you need to know.

- **Approximate KL per update**, computed as the mean of $(r - 1) - \log r$. It should sit around 0.005 to 0.02. Much less means you are wasting data, and much more means you are about to break something.
- **Clip fraction**, the share of samples outside the clip range. Between 0.05 and 0.3 is healthy.
- **Explained variance** of the critic, $1 - \text{Var}(R - V)/\text{Var}(R)$. Near 1 is good. Near 0 means the critic is useless as a baseline. Below 0 it is doing harm.
- **Entropy**. It should decline slowly. A cliff means premature collapse.

> EXAMPLE
> Suppose the return has stalled. If the KL is $10^{-4}$ and entropy is flat, the updates are too timid: raise the learning rate. If explained variance is near zero, the advantages are noise: fix the critic, reward scale or batch size first. If entropy has collapsed and returns are mediocre, the policy has converged to a poor local optimum: raise the entropy bonus or improve exploration. If everything looks healthy and the bot still plays badly, it is optimising your reward, and the reward is wrong.

## Why PPO wins, and when it does not

PPO needs only samples and log-probabilities, handles discrete, continuous and mixed actions, tolerates recurrent and transformer policies, and scales almost linearly with the number of simulators. Batches of millions of steps make the policy gradient accurate enough for its simplicity to be a strength.

Its weakness is data efficiency. Each sample is used for a few epochs and thrown away. When a simulator step costs milliseconds rather than microseconds, the off-policy methods of the next chapter are usually better.

> BACKGROUND
> The performance difference lemma is due to Kakade and Langford (2002), who already proposed conservative updates. TRPO and GAE followed in 2015 and PPO in 2017. The gap between PPO's popularity and its theory is large: the clipped objective has no simple guarantee like the bound above.
>
> When PPO moved to language models, some of its assumptions changed. Horizons are effectively one step long, a good critic is as large as the policy, and prompts can be sampled repeatedly. Chapter 13 shows how each change removed one component of PPO, until GRPO was left.

## Summary

- The surrogate objective reuses old data by reweighting actions, and ignores the change in the state distribution. It is only valid near the old policy.
- Closeness should be measured in distribution space. TRPO does so with a KL constraint, which yields a natural gradient step.
- PPO replaces the constraint with a clip that removes the incentive for large changes in the profitable direction. It is not a hard limit, so monitor the KL.
- In our experiment, ten epochs without a clip collapsed, one epoch was slow, and ten clipped epochs solved the task in every run.
- Much of PPO's performance lies in implementation details, above all normalisation of advantages, observations and value targets.
- KL, clip fraction, explained variance and entropy are the four gauges to keep in view.
