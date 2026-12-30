# The Reinforcement Learning Problem

Supervised learning tells you the right answer. Reinforcement learning only tells you how well you did, often long after the decision that mattered, and only for the thing you actually tried. This chapter sets up the formalism that makes such a problem tractable, and ends with a map of the methods in the rest of the book.

## What makes RL different

> INTUITION
> Imagine training an image classifier where, instead of a label, you get a single score after a thousand images, the score depends on all your predictions together, and your prediction on one image decides which image you see next. That is reinforcement learning.

Three difficulties set RL apart from supervised learning, and nearly every technique in this book addresses one of them.

- **Partial feedback.** You see the outcome of the action you took, not of those you did not. This creates the tension between [[exploration]] and [[exploitation]].
- **Delayed consequences.** A reward may be due to an action hundreds of steps earlier. Working out which one is the [[credit assignment]] problem.
- **Non-stationary data.** The policy generates its own training set. When the policy changes, the distribution changes, so a bad update can produce bad data, which produces worse updates.

The third has no real counterpart in ordinary supervised learning. A classifier that takes a bad gradient step still sees the same dataset next epoch. An agent that takes a bad step may never again visit the states it needs to recover. This is why so much of modern RL is about limiting the size of updates.

## Markov decision processes

> INTUITION
> We want a state that summarises everything about the past that matters for the future. Given such a state, planning becomes local: we can reason one step ahead and let recursion do the rest.

A [[Markov decision process]] (MDP) consists of states $s \in \mathcal{S}$, actions $a \in \mathcal{A}$, transition probabilities $P(s' \mid s, a)$, a reward $r(s,a)$, a starting distribution $\rho_0$, and a discount factor $\gamma \in [0,1]$. The Markov property says that the next state depends on the history only through the present state and action.

A [[policy]] $\pi(a \mid s)$ maps states to distributions over actions. Running it produces a [[trajectory]] $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots)$ with probability

$$
p_\pi(\tau) = \rho_0(s_0) \prod_{t \ge 0} \pi(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)
$$

The [[return]] from time $t$ is the discounted sum of future rewards:

$$
G_t = \sum_{k \ge 0} \gamma^k r_{t+k} = r_t + \gamma G_{t+1}
$$

The goal is a policy that maximises $J(\pi) = \mathbb{E}_{\tau \sim p_\pi}[G_0]$.

Notice where the policy appears in the trajectory probability, and where it does not. The dynamics $P$ do not depend on $\pi$. In Chapter 4 this will let us differentiate $J$ without knowing the dynamics at all.

### What the discount factor does

The discount has three separate roles, which are easy to confuse. Mathematically, it keeps infinite sums finite. As a modelling choice, it says that sooner is better, or equivalently that the episode ends with probability $1-\gamma$ at each step. In practice, it is mostly a variance control: rewards far in the future are noisy, and discounting them trades some bias for a cleaner signal.

A useful rule is that the effective horizon is about $1/(1-\gamma)$ steps. With $\gamma = 0.99$ the agent plans about 100 steps ahead. If your game takes 3,000 steps and is decided at the end, that value makes the agent nearly blind to winning.

> EXAMPLE
> Suppose a win gives reward 1 at step 1,000. With $\gamma = 0.99$, its value at the start is $0.99^{1000} \approx 4 \times 10^{-5}$. With $\gamma = 0.999$ it is about $0.37$. Repeating each action for four frames cuts the horizon to 250 decisions, and then even $\gamma = 0.99$ gives about $0.08$. Changing the frame rate is often easier than changing the algorithm.

### When the state is not visible

In many games the agent sees only an observation $o_t$, not the state. This is a partially observable MDP, or [[POMDP]]. The formally correct fix is to act on the belief $p(s_t \mid o_{\le t}, a_{<t})$. The practical fix is to give the policy a memory: stack the last few observations, use a recurrent network, or use a transformer over the history.

Whether a problem is Markov is therefore a property of your representation, not of the world. A single frame of Pong hides the ball's velocity. Two frames reveal it.

## Value functions and the Bellman equations

> INTUITION
> A value function is a compressed answer to the question "how good is it to be here?" Once you have it, you no longer need to think about the distant future, because the future is already folded into the value of the next state.

For a policy $\pi$, define the state value, the action value, and their difference, the [[advantage]]:

$$
V^\pi(s) = \mathbb{E}_\pi[G_t \mid s_t = s]
$$

$$
Q^\pi(s,a) = \mathbb{E}_\pi[G_t \mid s_t = s, a_t = a]
$$

$$
A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)
$$

The advantage says how much better an action is than the policy's average behaviour in that state. By construction it averages to zero under $\pi$. It is the quantity that policy gradient methods, including every GRPO variant, try to estimate.

Substituting $G_t = r_t + \gamma G_{t+1}$ into the definitions gives the [[Bellman expectation equation]]:

$$
V^\pi(s) = \mathbb{E}_{a \sim \pi,\, s' \sim P}\left[ r(s,a) + \gamma V^\pi(s') \right]
$$

For a finite MDP this is a linear system, $V = r_\pi + \gamma P_\pi V$, with solution

$$
V^\pi = (I - \gamma P_\pi)^{-1} r_\pi = \sum_{k \ge 0} \gamma^k P_\pi^k r_\pi
$$

If you come from physics, you will recognise a resolvent: value is the reward field propagated by the discounted dynamics, exactly like a Green's function response to a source.

The optimal value function satisfies a nonlinear version, the [[Bellman optimality equation]]:

$$
Q^*(s,a) = r(s,a) + \gamma\, \mathbb{E}_{s' \sim P}\left[ \max_{a'} Q^*(s',a') \right]
$$

Acting greedily with respect to $Q^*$ is optimal. That is a strong statement: an optimal deterministic policy always exists in a finite MDP, and it can be found by looking one step ahead. Neither holds with hidden information or adaptive opponents, as Chapter 9 will show.

### Why iterating the Bellman equation works

Write the right-hand side of the optimality equation as an operator $\mathcal{T}$ acting on $Q$. For any two functions,

$$
\| \mathcal{T}Q_1 - \mathcal{T}Q_2 \|_\infty \le \gamma\, \| Q_1 - Q_2 \|_\infty
$$

The reason is that a maximum is non-expansive, $|\max_a f - \max_a g| \le \max_a |f - g|$, and averaging over $s'$ cannot increase the largest error. The factor $\gamma$ then shrinks it. So $\mathcal{T}$ is a contraction, and by Banach's fixed point theorem repeated application converges geometrically to the unique fixed point $Q^*$.

> KEY
> The contraction holds in the maximum norm. Function approximation projects onto a set of representable functions in a different norm, and the combination need not contract. This one mismatch is the source of most instability in deep value-based RL. Chapter 3 returns to it.

## The smallest RL problem: bandits

> INTUITION
> Strip away states and delayed effects, and one difficulty remains: you only learn about what you try. A slot machine you abandoned after two unlucky pulls might be the best one in the room, and you will never know.

A [[multi-armed bandit]] has one state and $K$ actions with unknown mean rewards $q(a)$. We track estimates $\hat{q}(a)$ and counts $n(a)$. Always picking the best-looking arm fails, because an unlucky start can lock out the best arm for good. The standard measure of failure is [[regret]], the reward lost compared with always playing the best arm.

There are three classic ways to explore, and scaled-up versions of each appear in Chapter 8.

- **Dithering.** With probability $\varepsilon$, act at random. This is simple, but it wastes effort on arms already known to be bad, so with a fixed $\varepsilon$ the regret grows linearly forever.
- **Optimism.** Choose the arm with the highest plausible value. The UCB rule adds a bonus that shrinks as an arm is tried.
- **Posterior sampling.** Maintain a posterior over each arm's value, draw one sample from each, and pick the largest. This is Thompson sampling. Arms are tried in proportion to the probability that they are best.

The UCB rule is

$$
a_t = \operatorname{argmax}_a \left[ \hat{q}(a) + c \sqrt{\frac{\ln t}{n(a)}} \right]
$$

Its form follows from concentration of measure. By Hoeffding's inequality, the sample mean of $n$ bounded rewards deviates from the truth by more than about $\sqrt{\ln t / n}$ with a probability that is polynomially small in $t$. Playing the largest upper bound means that you are either right, or you learn something. The regret then grows only logarithmically.

This formula has had a remarkable career. Applied at every node of a search tree it becomes UCT, the rule behind Monte Carlo tree search, and with a learned prior it becomes the selection rule of AlphaZero (Chapter 7).

> NOTE
> A [[contextual bandit]] adds a state that is observed before each choice but not influenced by it. Single-turn language model training is a contextual bandit if you regard the whole answer as one action: the prompt is the context, and there is no next state. This is why much of the machinery for long horizons turns out to be optional in Chapters 11 to 13.

## A map of the methods

> INTUITION
> Methods differ mainly in what they represent. You can learn how the world works, how good things are, or what to do. Each choice makes some problems easy and others hard.

![fig:method_map] A map of the main families. The boundaries are porous: AlphaZero plans with a model and also learns a policy and a value function.

**Model-based methods** use the dynamics, either given or learned, to plan. They use data efficiently, and with a perfect simulator they are extremely strong. With a learned model they inherit its errors.

**Value-based methods** learn $Q$ and act greedily. They can reuse old data, because the Bellman optimality equation holds for transitions from any policy. They struggle when the maximum over actions is hard to compute, and when function approximation interacts badly with bootstrapping.

**Policy-based methods** adjust the policy directly to increase return. They handle continuous, structured or enormous action spaces, such as the set of all token sequences. The cost is that the gradient is noisy, and data normally has to come from the current policy.

**Actor-critic methods** learn both, using the value function to reduce the noise in the policy update. Most methods in use today belong here.

A second distinction cuts across these. [[On-policy]] methods learn from data generated by the current policy and then discard it. [[Off-policy]] methods can learn from data generated by others, including past versions of themselves. Off-policy learning needs fewer environment steps. On-policy learning is more stable and easier to parallelise. Which you prefer depends mostly on how expensive a simulator step is.

| Question | On-policy (PPO) | Off-policy (SAC, DQN) |
| --- | --- | --- |
| Data reuse | A few epochs | Many updates per sample |
| Best when | Simulation is cheap | Simulation is expensive |
| Main risk | Too large an update | Diverging value estimates |
| Typical state | Rollout buffer | Replay buffer |

> BACKGROUND
> The formalism comes from Bellman's work on optimal control in the 1950s, and the learning side from psychology and AI in the 1980s. The two were joined by Sutton's temporal-difference learning and Watkins's Q-learning. The control community uses costs instead of rewards and $u$ for actions, but the equations are the same.
>
> Language models fit the same frame. The state is the text so far, the action is the next token, the transition is deterministic concatenation, and the reward usually arrives only at the end. The dynamics are known and trivial, and all the difficulty sits in the size of the action space and the quality of the reward. Chapter 11 develops this view.

## Summary

- RL differs from supervised learning through partial feedback, delayed consequences, and data that depends on the policy.
- An MDP makes planning local. Whether the Markov property holds depends on your state representation.
- The effective horizon is about $1/(1-\gamma)$ decisions. Check it against the length of your game before anything else.
- Value functions satisfy recursive Bellman equations, and the Bellman operator is a $\gamma$-contraction in the maximum norm.
- The advantage $A = Q - V$ measures how much better an action is than average, and is the central quantity in policy optimisation.
- Methods represent a model, a value, a policy, or a combination. On-policy methods suit cheap simulation, off-policy methods suit expensive simulation.
