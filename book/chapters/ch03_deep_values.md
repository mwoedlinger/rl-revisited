# Values with Neural Networks

Tables do not scale. Chess has more positions than you could store, and a camera image never repeats exactly. Replacing the table with a neural network buys generalisation, but it breaks the convergence argument of Chapter 1. This chapter explains what goes wrong and which repairs turned out to matter.

## What breaks

> INTUITION
> In supervised learning the target stands still. In deep Q-learning, the target is computed by the network you are training. It is like fitting a curve to points that move whenever you adjust the curve. If raising the prediction raises the target by more, the chase never ends.

Let $Q_\theta(s,a)$ be a network. The natural loss is the squared TD error,

$$
L(\theta) = \mathbb{E}\left[ \left( y - Q_\theta(s,a) \right)^2 \right]
$$

$$
y = r + \gamma \max_{a'} Q_\theta(s',a')
$$

and we treat $y$ as a constant when differentiating. This is a [[semi-gradient]] method: it ignores the dependence of the target on $\theta$, so it is not gradient descent on any fixed objective. There is no loss guaranteed to go down.

To see how this can diverge, consider two states whose values are both controlled by one weight, $V(s_1) = w$ and $V(s_2) = 2w$, with a transition from $s_1$ to $s_2$ and zero reward. The TD error at $s_1$ is $2\gamma w - w$, and the update is

$$
w \leftarrow w + \alpha (2\gamma - 1) w
$$

For $\gamma > 1/2$ the weight grows without bound, although the true values are zero. Updating $s_1$ upwards raises $s_2$ twice as much, which raises the target for $s_1$. If we also updated $s_2$ as often as it is visited under the real dynamics, its own errors would pull $w$ back down. The divergence needs a mismatch between the states we update and the states we visit.

> KEY
> The [[deadly triad]]: function approximation, bootstrapping, and off-policy data. Any two are safe under reasonable conditions. All three together can diverge, even with linear features, exact expectations, and tiny step sizes.

![fig:baird] Baird's counterexample: seven states, linear features, zero reward, and expected updates without any sampling noise. With an off-policy weighting of states the values explode, while the on-policy weighting is stable.

In terms of Chapter 1, the Bellman operator contracts in the maximum norm. Fitting the network projects onto representable functions in a norm weighted by the data distribution. The two steps together contract only when that weighting matches the policy's own state distribution.

Deep Q-learning needs all three elements, so it lives in dangerous territory. In practice outright divergence is less common than theory permits. What is very common is a softer failure, with values that are inflated and unstable for long stretches.

## DQN and its two stabilisers

> INTUITION
> If the trouble is that the data is correlated and the target moves, then shuffle the data and freeze the target.

The [[deep Q-network]] (DQN, Mnih and colleagues, 2015) learned to play dozens of Atari games from pixels with one architecture and one set of hyperparameters. It added two devices to Q-learning:

- **Experience replay.** Store transitions in a large buffer and train on random minibatches. This breaks temporal correlation, reuses data, and averages over many past policies.
- **Target network.** Compute the targets with an older copy of the weights $\bar\theta$, refreshed every few thousand steps, or tracked slowly with $\bar\theta \leftarrow (1-\tau)\bar\theta + \tau\theta$.

The target network turns the moving target into a sequence of ordinary regression problems, each of which is one approximate step of value iteration.

```
initialise Q, target Q' = Q, replay buffer D
loop:
    act eps-greedily in state s, store (s, a, r, s', done) in D
    sample a minibatch from D
    y = r + gamma * (1 - done) * max_a' Q'(s', a')
    take a gradient step on huber(Q(s, a) - y)
    every C steps: Q' = Q
```

## The fixes that mattered

> INTUITION
> The maximum of noisy numbers is larger than the maximum of the true ones. Q-learning takes a maximum at every step and feeds it back into itself, so small noise turns into systematic optimism.

### Overestimation and double Q-learning

Suppose all actions have true value zero, and our estimates carry independent unit noise. The expected maximum is not zero:

![fig:maxbias] The maximisation bias. All actions are worth exactly 0, but the maximum of noisy estimates grows with the number of actions. Selecting with one estimate and evaluating with another removes the bias.

In our simulation, the bias reaches 1.8 standard deviations with 16 actions. The remedy is to use separate noise for selecting an action and for evaluating it. [[Double DQN]] uses the two networks that are already there:

$$
y = r + \gamma\, Q_{\bar\theta}\!\left(s', \operatorname{argmax}_{a'} Q_\theta(s',a')\right)
$$

The two networks are not independent, so the bias is reduced rather than eliminated. In continuous control the usual choice is more drastic: train two critics and take the smaller, which errs towards pessimism (Chapter 6).

### Distributional values

Instead of the expected return, predict its whole distribution. The random return satisfies its own Bellman equation, $Z(s,a) = r + \gamma Z(s',a')$, where both sides are equal in distribution. The C51 algorithm represents $Z$ as a categorical distribution over fixed bins and trains with cross-entropy.

One would expect the benefit to come from modelling risk. But the agent still acts on the mean, so risk is not used at all. The benefit seems to come largely from optimisation. Classification losses have bounded, well-behaved gradients even when targets are non-stationary and vary in scale, whereas squared error does not. The same trick of turning regression into classification appears in MuZero, DreamerV3, and most recent large critics. If you have worked on depth estimation or keypoint regression, you will have seen discretised targets beat direct regression for the same reason.

### Smaller but reliable gains

- **n-step returns** with $n$ around 3 speed up propagation. They are technically biased off-policy, and in practice worth it.
- **Prioritised replay** samples transitions with a large TD error more often, with importance weights to correct for it.
- **Dueling networks** split $Q$ into a state value and an advantage, which helps when most actions barely matter.
- **Noisy networks** replace ε-greedy with learned parameter noise, so exploration depends on the state.

Rainbow (2017) combined these with double and distributional learning. In its ablations, prioritised replay and multi-step returns were the most important components, followed by the distributional loss.

## Replacing tricks with normalisation

> INTUITION
> The two-state example diverged because a small weight change could make the value of the next state grow without limit. If features are normalised, their magnitude is bounded, and the feedback loop loses its gain.

Replay and target networks have costs. Replay needs memory and forces the data to be old. A target network delays learning on purpose. A more recent line of work asks whether we can remove them by making the network itself better behaved.

[[PQN]], parallelised Q-learning (Gallici and colleagues, arXiv 2407.04811), makes this case most cleanly. The authors prove that LayerNorm with $\ell_2$ regularisation can make TD learning converge without a target network, even off-policy and with nonlinear networks. The algorithm that follows is short: run many environments in parallel, compute λ-returns on short rollouts, add LayerNorm, and drop both the buffer and the target network. The parallel environments provide the decorrelation that replay used to provide.

They report results competitive with Rainbow on Atari and with recurrent PPO on Craftax, and training up to 50 times faster than traditional DQN, since everything can run on the GPU. For a discrete-action game with a fast simulator, PQN is one of the simplest strong baselines available.

> PITFALL
> When a value-based agent fails, plot the average predicted $Q$ against the discounted return actually achieved. If predictions climb far above the returns, you have overestimation or divergence, and more training will not help. If they agree but the policy is poor, the problem is exploration or reward design.

Deep RL networks also suffer from a subtler problem, [[loss of plasticity]]. After long training on shifting targets, networks become worse at fitting new ones: units die, weight norms grow, and the effective rank of the features falls. Periodic resets of part of the network help surprisingly often. Normalisation and weight constraints address the same problem more smoothly, and Chapter 6 shows how far that idea has been pushed.

## What to expect in practice

> INTUITION
> A deep Q-network is a slow, delayed control loop. Most settings are about keeping the loop gain low enough to be stable and high enough to learn within your budget.

Some settings matter far more than others. In rough order of importance:

- **Reward scale.** Q-values inherit the scale of returns, and the network must output them. Clip or rescale rewards so that returns are of order 1 to 10, or use a distributional critic whose bins cover the range.
- **Learning rate and network normalisation.** With LayerNorm in the critic, a wide range of learning rates works. Without it, tuning is delicate.
- **Exploration schedule.** Anneal $\varepsilon$ from 1 to about 0.05 over the first tenth or so of training. If the reward is never seen in that phase, nothing else matters.
- **Update-to-data ratio.** More updates per step extract more from each sample, until the network overfits to its early data.
- **Buffer size.** A large buffer decorrelates but contains stale behaviour. In self-play, where the opponent changes, old transitions can be actively wrong.

> EXAMPLE
> A sanity ladder for a new implementation. First, a one-step environment with constant reward 1: the value should converge to 1. Second, a two-step chain with reward at the end: this tests bootstrapping and discounting. Third, CartPole. Only then your real game. Each rung is cheap and isolates a class of bugs that is very hard to diagnose at full scale.

One limitation is structural. The maximum over actions must be cheap to compute, so plain DQN needs a small discrete action set. With several simultaneous choices, such as a direction, a kick and a sprint button, the joint action space is a product and grows quickly. You can enumerate a small product, factorise $Q$ into a sum over components, or move to a policy-based method, for which factorised actions are natural.

> BACKGROUND
> The lineage runs from TD-Gammon (Tesauro, 1992), which reached expert backgammon with a small network and self-play, to DQN two decades later. TD-Gammon learned on-policy with TD(λ), avoiding the worst corner of the triad, and backgammon's dice supplied exploration for free. Early attempts to repeat its success elsewhere often failed, partly for lack of both.
>
> Value-based methods are now less visible than PPO, but they never went away. They dominate when samples are expensive and actions are discrete. The open question is scaling: supervised networks improve predictably with size, while value networks did so only once their normalisation was fixed.

## Summary

- Semi-gradient TD does not minimise a fixed loss, and it can diverge when function approximation, bootstrapping and off-policy data are combined.
- DQN stabilises Q-learning with replay (shuffled, reusable data) and target networks (temporarily fixed targets).
- Maximising over noisy estimates creates optimism. Double estimators and pessimistic minima counteract it.
- Distributional critics help mainly by making optimisation easier: classification copes with non-stationary targets better than regression.
- PQN shows that LayerNorm and parallel environments can replace both replay and target networks.
- Always compare predicted values with achieved returns when debugging.
