# Off-Policy Learning and Fast Simulation

PPO throws data away. If each sample is expensive, as on a real robot or in a slow game engine, that is a waste. Off-policy actor-critics keep everything and learn from it many times. This chapter explains how they work, why they were long considered fragile, and how two recent developments, better-regularised networks and massively parallel simulation, have changed the picture.

## Differentiating through the critic

> INTUITION
> REINFORCE asks "was that action good?" and learns from a yes or no. If you have a differentiable critic, you can ask "which way should I change the action to make it better?" and get a direction.

With continuous actions we cannot enumerate $\max_a Q(s,a)$. Instead we train a policy network $\mu_\phi(s)$ to output the maximiser. The chain rule gives the [[deterministic policy gradient]]:

$$
\nabla_\phi J = \mathbb{E}_{s \sim \mathcal{D}}\left[ \nabla_a Q_\theta(s,a)\Big|_{a = \mu_\phi(s)}\, \nabla_\phi \mu_\phi(s) \right]
$$

The states come from a replay buffer. The action comes from the current policy, not from the buffer, so no importance weights are needed. The critic is trained by Q-learning with the policy standing in for the maximum:

$$
y = r + \gamma\, Q_{\bar\theta}(s', \mu_{\bar\phi}(s'))
$$

This is DDPG (2015). It is sample-efficient and notoriously unstable. The reason is easy to see: the actor actively searches for actions where the critic is too high. If the critic has a spurious peak, the actor climbs it, and the Bellman target then spreads the error to other states. It is an adversarial attack on your own value function, run at every step.

### TD3: three patches

[[TD3]] (Fujimoto and colleagues, 2018) addresses this with three changes:

- **Clipped double critics.** Train two critics and use the smaller in the target. Errors now lean towards pessimism, which does not amplify itself, because the actor avoids underestimated actions instead of seeking them out.
- **Delayed policy updates.** Update the actor less often than the critic, so that it climbs a surface that has had time to settle.
- **Target policy smoothing.** Add clipped noise to the target action, so that narrow peaks in the critic are averaged out.

The target becomes

$$
y = r + \gamma \min_{i=1,2} Q_{\bar\theta_i}\!\left( s',\; \mu_{\bar\phi}(s') + \epsilon \right)
$$

## Soft actor-critic

> INTUITION
> Two actions that are equally good should be equally likely. An agent that keeps its options open explores better, recovers better from perturbations, and offers the critic fewer sharp corners to get wrong.

Maximum-entropy RL adds the policy's entropy to the reward at every step:

$$
J(\pi) = \mathbb{E}_\pi\left[ \sum_t \gamma^t \left( r(s_t,a_t) + \alpha\, \mathcal{H}(\pi(\cdot \mid s_t)) \right) \right]
$$

The [[temperature]] $\alpha$ sets the price of being predictable. What is the best policy for a given $Q$? Maximise $\mathbb{E}_{a \sim \pi}[Q(s,a) - \alpha \log \pi(a \mid s)]$ over distributions. With a Lagrange multiplier for normalisation, setting the derivative to zero gives $Q(s,a) - \alpha \log \pi(a \mid s) - \alpha = \text{const}$, hence

$$
\pi^*(a \mid s) = \frac{\exp\left( Q(s,a)/\alpha \right)}{\int \exp\left( Q(s,b)/\alpha \right) db}
$$

This is a Boltzmann distribution with energy $-Q$. Insert it back, and the value of the state is a free energy, a smooth version of the maximum:

$$
V(s) = \alpha \log \int \exp\left( Q(s,a)/\alpha \right) da
$$

![fig:maxent] The optimal maximum-entropy policy for a value function with two peaks. At high temperature it ignores the values, at low temperature it concentrates on the best peak, and in between it keeps both options alive.

[[SAC]] (Haarnoja and colleagues, arXiv 1812.05905) turns this into an algorithm. The critic target includes the entropy term:

$$
y = r + \gamma \left( \min_{i} Q_{\bar\theta_i}(s',a') - \alpha \log \pi_\phi(a' \mid s') \right), \quad a' \sim \pi_\phi
$$

The actor cannot represent the Boltzmann distribution exactly, so it is fitted by minimising the KL divergence to it, which amounts to

$$
\min_\phi\; \mathbb{E}_{s \sim \mathcal{D},\, \epsilon \sim \mathcal{N}}\left[ \alpha \log \pi_\phi(a_\phi \mid s) - \min_i Q_{\theta_i}(s, a_\phi) \right]
$$

where $a_\phi = \tanh(\mu_\phi(s) + \sigma_\phi(s)\,\epsilon)$ is reparameterised, exactly as in a VAE, so gradients flow through the sample. Since a Gaussian is fitted under the reverse KL, it will cover one of several peaks rather than all of them.

Finally, SAC tunes $\alpha$ automatically. You specify a target entropy, by convention minus the number of action dimensions, and $\alpha$ is raised when the policy is more deterministic than the target and lowered otherwise. This removes the most sensitive hyperparameter, and is a large part of why SAC became the default for continuous control.

> NOTE
> The same structure returns in language models. Replace the entropy by the KL divergence to a reference model, which is entropy relative to a non-uniform prior, and the optimal policy becomes $\pi_{\text{ref}} \exp(r/\beta)$. RLHF is maximum-entropy RL with the pretrained model as the prior.

```
loop:
    act with pi, store (s, a, r, s', done)
    repeat UTD times:
        sample a batch
        a' ~ pi(s');  y = r + gamma * (1 - done) * (min Q'(s', a') - alpha * logp(a'))
        update both critics towards y
        update the actor: minimise alpha * logp(a) - min Q(s, a), a ~ pi(s)
        update alpha towards the target entropy
        slowly move target critics towards critics
```

## Scaling the critic

> INTUITION
> In computer vision, a bigger network was nearly always better once we had residual connections and normalisation. For years deep RL seemed to be an exception, with three-layer MLPs of 256 units as the state of the art. It turned out not to be an exception, only late.

Two quantities determine how much learning you extract from each environment step: the size of the network and the [[update-to-data ratio]] (UTD). Naively raising either used to make agents worse. A big critic fits its early, unrepresentative data and cannot adapt afterwards, and high UTD amplifies overestimation.

Three recent designs show that regularisation removes much of this problem.

- **BRO** (Nauman and colleagues, arXiv 2405.16158) stands for "bigger, regularised, optimistic". It uses a critic far larger than was customary, with LayerNorm, weight decay and periodic resets, and optimistic exploration on top. The authors report the first near-optimal model-free policies on the difficult Dog and Humanoid tasks, and that scaling the critic matters much more than scaling the actor.
- **SimBa** (Lee and colleagues, arXiv 2410.09754) contributes an architecture and nothing else: running normalisation of observations, pre-norm residual blocks, and a final LayerNorm. Dropped into SAC, it matches or beats more complex methods. It also helps PPO.
- **SimbaV2** (arXiv 2502.15280) replaces LayerNorm by projection onto a hypersphere, for weights as well as features, and uses a distributional critic with reward scaling. With one update per step it reports a normalised score of 0.848 averaged over 57 continuous control tasks, above BRO (0.807) and SimBa (0.818) at eight updates per step. It scales with UTD without resets.

If you know the vision literature, the SimBa block will look familiar: it is a transformer block without the attention. The common principle is that non-stationary targets make norms grow, growing norms shrink the effective learning rate, and the network slowly freezes. Constraining the norms keeps it plastic.

> KEY
> Before reaching for a new algorithm, fix the architecture: normalise the observations, use residual blocks with LayerNorm, and make the critic wider. It is the cheapest known improvement for off-policy RL.

## When simulation is nearly free

> INTUITION
> Replay buffers and careful data reuse are answers to a shortage of data. If a GPU can simulate thousands of environments at once, the shortage moves from samples to wall-clock time, and the best algorithm changes.

GPU-based simulators such as Isaac and MuJoCo's MJX, environments written entirely in JAX, and optimised C environments, such as those in the PufferLib project, produce from hundreds of thousands to millions of steps per second. The policy network and simulator can then live on the same device with no data transfer. In this regime, the number of samples hardly matters. What counts is how fast the policy improves per second.

PPO was the default here for years, because it parallelises trivially. Two results have since complicated that picture.

**PQN**, introduced in Chapter 3, brings Q-learning into this regime for discrete actions by dropping the replay buffer and target network.

**FastTD3** (Seo and colleagues, arXiv 2505.22642) does it for continuous control. It is TD3 with parallel environments, very large batches (up to 32,000 transitions), a distributional critic, and tuned hyperparameters. The authors report solving a range of HumanoidBench tasks in under three hours on a single A100 GPU. The largest gains come from things that are not algorithmic: more diverse data in every batch, and lower-variance gradients.

The theoretical distinction between on-policy and off-policy has thus become less important in practice than the engineering regime you are in.

| Regime | Typical speed | Good first choice |
| --- | --- | --- |
| Real robot or slow engine | under 100 steps per second | SAC with a SimBa-style critic, high UTD |
| Ordinary CPU game | 1k to 50k steps per second | PPO; SAC or DQN if learning stalls on data |
| Vectorised C or GPU simulator | over 100k steps per second | PPO or PQN; FastTD3 for continuous actions |

> PITFALL
> Measure where time goes before you optimise. If the simulator takes 90 per cent of the wall-clock time, a more sample-efficient algorithm helps. If the network update takes 90 per cent, a faster simulator changes nothing. In hobby projects, rewriting the environment so that it runs a hundred times faster is often the largest single improvement available, and beats any change of algorithm.

> BACKGROUND
> Maximum-entropy RL has roots in inverse RL (Ziebart, 2008) and in the view of control as probabilistic inference, where actions are latent variables and optimality is an observed event. In that picture, SAC performs variational inference, and the soft Bellman backup is message passing.
>
> The open questions concern scale. Critics now benefit from width, but gains flatten far earlier than in language modelling, and it is unclear whether the limit is the objective, the data, or the architecture.

## Summary

- Off-policy actor-critics learn from a replay buffer and push gradients through the critic into the policy.
- The actor exploits errors in the critic. Twin critics, delayed updates and target smoothing contain the damage.
- SAC maximises reward plus entropy. Its optimal policy is a Boltzmann distribution over Q-values, with an automatically tuned temperature.
- Normalised, residual, wider critics (BRO, SimBa, SimbaV2) let off-policy RL benefit from larger networks and more updates.
- With massively parallel simulation, wall-clock time replaces sample count as the budget, and simple methods with huge batches do best.
- Choose the algorithm by the speed of your simulator, and speed up the simulator first.
