# Learning Values from Experience

If we knew the value of every state, acting well would be easy. This chapter covers the ways to find those values, first with a known model and then from experience alone. One idea does most of the work: improve a guess using another guess, slightly later in time.

## Dynamic programming

> INTUITION
> Value flows backwards from reward. States next to the goal learn their value first, then their neighbours, and so on, like a wavefront spreading from the source.

With a known model, we can turn the Bellman optimality equation into an update and sweep over all states. This is [[value iteration]]:

$$
V_{k+1}(s) = \max_a \left[ r(s,a) + \gamma \sum_{s'} P(s' \mid s,a)\, V_k(s') \right]
$$

![fig:value_iteration] Value iteration in a small maze with a discount of 0.95. Black cells are walls and G is the goal. After k sweeps, only states within k steps of the goal have non-zero value.

The contraction from Chapter 1 gives the rate: the error shrinks by at least a factor $\gamma$ per sweep.

[[Policy iteration]] instead alternates two steps. Evaluate the current policy to get $V^\pi$, then make the policy greedy with respect to it. The [[policy improvement theorem]] guarantees progress. If $\pi'$ is greedy with respect to $Q^\pi$, then $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ in every state. Apply this inequality repeatedly along the trajectory of $\pi'$:

$$
V^\pi(s) \le \mathbb{E}\left[ r_0 + \gamma V^\pi(s_1) \right] \le \mathbb{E}\left[ r_0 + \gamma r_1 + \gamma^2 V^\pi(s_2) \right] \le \dots \le V^{\pi'}(s)
$$

where all expectations follow $\pi'$. Each switch to a better action is worth something, and the gains add up.

> KEY
> Almost all of RL is [[generalised policy iteration]]: an evaluation process that makes values consistent with the policy, and an improvement process that makes the policy greedier with respect to the values. The two chase each other. Algorithms differ in how exactly, and how far, each step goes.

Dynamic programming needs the model and visits every state. The rest of the chapter removes the first requirement. Chapter 3 removes the second.

## Monte Carlo and temporal differences

> INTUITION
> You are driving home and hit an unexpected traffic jam. Must you wait until you arrive to revise your estimate of the travel time? Of course not. Your new prediction at the jam is already evidence that the earlier one was too optimistic. Monte Carlo waits for the arrival. Temporal-difference learning updates at the jam.

Without a model, we can estimate $V^\pi$ from sampled trajectories. [[Monte Carlo]] evaluation moves the estimate towards the observed return:

$$
V(s_t) \leftarrow V(s_t) + \alpha \left[ G_t - V(s_t) \right]
$$

The target is unbiased, but it sums many random rewards, so its variance is high. It is also only available when the episode ends.

[[Temporal-difference]] learning replaces the unknown remainder of the return by the current estimate. This is called [[bootstrapping]]:

$$
V(s_t) \leftarrow V(s_t) + \alpha\, \delta_t
$$

$$
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
$$

The [[TD error]] $\delta_t$ is the difference between successive predictions. Its target involves only one random reward and one transition, so its variance is low, but it is biased while $V$ is wrong.

There is a deeper difference. On a fixed batch of data, Monte Carlo finds the values that best fit the observed returns. TD finds the values of the maximum-likelihood Markov model of the data. TD uses the Markov structure, which helps when the structure is real and hurts when the state representation hides something.

### Bridging the two

Nothing forces us to bootstrap after exactly one step. The [[n-step return]] uses $n$ real rewards before trusting the estimate:

$$
G_t^{(n)} = \sum_{k=0}^{n-1} \gamma^k r_{t+k} + \gamma^n V(s_{t+n})
$$

With $n=1$ this is TD, and with $n = \infty$ it is Monte Carlo.

![fig:nstep] Error of n-step methods on a 19-state random walk, averaged over the first 10 episodes and 60 repetitions. Intermediate n is best. Larger n also needs a smaller step size.

In this experiment the best setting for one-step TD reaches an error of about 0.35, against 0.27 for $n=4$. Pure Monte Carlo does worst. The exact optimum depends on the problem, but the U-shape is typical. One-step targets propagate information slowly, while long returns are noisy.

Rather than pick one $n$, we can average over all of them with geometric weights. This is the [[λ-return]]:

$$
G_t^\lambda = (1-\lambda) \sum_{n \ge 1} \lambda^{n-1} G_t^{(n)}
$$

There is a tidy way to rewrite it. Each n-step return telescopes into TD errors, $G_t^{(n)} - V(s_t) = \sum_{k<n} \gamma^k \delta_{t+k}$ (holding $V$ fixed). Insert this in the average and exchange the order of the sums:

$$
G_t^\lambda - V(s_t) = \sum_{k \ge 0} (\gamma\lambda)^k\, \delta_{t+k}
$$

So the λ-return error is an exponentially discounted sum of one-step surprises. Remember this formula. In Chapter 4 it reappears, unchanged, as generalised advantage estimation, a component of nearly every PPO implementation.

Seen from the other direction, each TD error should be sent back to all recently visited states with decaying weight. That gives TD(λ) with [[eligibility traces]], which can be computed online without storing the trajectory.

> PITFALL
> Distinguish episodes that end from episodes that you cut off. If the game is over, the value of the next state is zero. If you merely hit a time limit, the state still has value, and you must bootstrap from $V(s_{t+1})$. Treating a timeout as a real ending teaches the agent that perfectly good states are worthless. It is one of the most common bugs in RL code.

## Learning to act: SARSA and Q-learning

> INTUITION
> State values tell you where you would like to be, but you need a model to know how to get there. Action values include the first move, so you can act on them directly.

To control without a model, learn $Q$ and act mostly greedily, with some random exploration. In an [[ε-greedy]] policy, a random action is taken with probability $\varepsilon$.

SARSA bootstraps from the action that the policy actually takes next:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[ r + \gamma Q(s',a') - Q(s,a) \right]
$$

[[Q-learning]] bootstraps from the best action, whatever is taken next:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[ r + \gamma \max_{a'} Q(s',a') - Q(s,a) \right]
$$

SARSA is on-policy: it learns the value of the exploring policy, mistakes included. Q-learning is off-policy: it learns about the greedy policy while following another one.

![fig:cliff] Return during learning on the cliff-walking task, averaged over 60 runs, with ε = 0.1 throughout. The shortest path runs along a cliff that costs 100 to fall from.

The cliff-walking task makes the difference visible. Q-learning learns the optimal path along the cliff edge and, because it still explores, regularly falls off. It averaged about -49 per episode at the end of our run. SARSA takes its own exploration into account, learns a safer route, and averaged about -28. Neither is wrong. They answer different questions. If exploration is switched off afterwards, Q-learning's path is the better one.

This carries over directly to games. If your deployed bot acts with noise, or its actuators do, train it with that noise so that it learns to keep a margin.

### The off-policy correction, and why Q-learning does not need one

One-step Q-learning can use any transition from any source, because $r$ and $s'$ depend only on $(s,a)$ and the maximum does not refer to the behaviour policy. That is what makes replay buffers possible.

Longer returns lose this property. In an n-step return, the intermediate rewards depend on actions chosen by the behaviour policy $\mu$. To evaluate $\pi$ from them correctly, the samples need an [[importance weight]]:

$$
\rho_{t:t+n} = \prod_{k=t}^{t+n-1} \frac{\pi(a_k \mid s_k)}{\mu(a_k \mid s_k)}
$$

This is unbiased when $\mu$ covers $\pi$, but a product of many ratios has a variance that can grow exponentially with length. Practical methods truncate the ratios, as in Retrace and V-trace, or simply ignore the problem for small $n$, as DQN variants with 3-step returns do.

> KEY
> Products of probability ratios over long sequences explode or vanish. The same problem drives design decisions in PPO (Chapter 5) and, with sequences of ten thousand tokens, in GSPO and CISPO (Chapter 13).

## Learning and planning together

> INTUITION
> Experience is expensive and thinking is cheap. After one real step, you can replay, imagine and re-derive many consequences before taking the next.

The [[Dyna]] architecture, from Sutton around 1990, combines both halves of this chapter. After each real transition, do three things: apply a Q-learning update, record the transition in a model, and then perform $k$ further Q-learning updates on transitions drawn from that model.

```
loop:
    take action a in s, observe r, s'
    update Q(s, a) from (r, s')
    model[s, a] = (r, s')
    repeat k times:
        pick a previously seen (s, a); (r, s') = model[s, a]
        update Q(s, a) from (r, s')
```

In a maze with $k = 50$, a single successful episode is enough to spread value over most of the visited region. With $k=0$, only the last step before the goal learns anything from the first success.

If the model is a lookup of past transitions, Dyna is the same thing as experience replay, the device that made deep Q-learning work (Chapter 3). If the model is a neural network that generates new transitions, Dyna is the ancestor of Dreamer (Chapter 7). The number $k$ survives as the [[update-to-data ratio]], one of the most important settings in modern off-policy learning (Chapter 6).

Dyna also shows the danger. When the environment changes, or the model is wrong, planning reinforces the error with great efficiency. The more you plan, the more your model's quality matters.

> BACKGROUND
> TD learning has a famous counterpart in neuroscience. In the 1990s, Schultz, Dayan and Montague showed that the firing of dopamine neurons closely resembles a TD error: it responds to unexpected reward, shifts to the cue that predicts the reward, and dips when an expected reward fails to arrive.
>
> Tabular Q-learning converges with probability one if every state-action pair is visited infinitely often and step sizes decay suitably. The convergence proof relies on the table. Once values are represented by a network, that guarantee is gone, which is where the next chapter begins.

## Summary

- Dynamic programming spreads value backwards from reward. It needs a model.
- Generalised policy iteration, evaluating and improving in alternation, underlies nearly all RL algorithms.
- Monte Carlo targets are unbiased and noisy. TD targets are biased and quiet. n-step and λ-returns interpolate, and intermediate settings usually win.
- The λ-return error is a discounted sum of TD errors, $\sum_k (\gamma\lambda)^k \delta_{t+k}$.
- SARSA learns the value of what you do, Q-learning the value of what you could do.
- Bootstrap at time limits, but not at real endings.
- One-step Q-learning can reuse any data. Longer off-policy returns need importance weights, whose variance grows with length.
