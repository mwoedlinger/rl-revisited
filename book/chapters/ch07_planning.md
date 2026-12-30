# Planning and World Models

The methods so far react: they see a state and output an action. A chess player also thinks ahead. If you can simulate the consequences of a move, you can use computation at decision time to correct the errors of your intuition. This chapter covers how to search, how search and learning reinforce each other, and what to do when you have to learn the simulator as well.

## Monte Carlo tree search

> INTUITION
> You cannot examine every line of play. Look briefly at all moves, more deeply at those that seem promising, and stop looking at those that keep going wrong. The result is a tree that is deep where it matters and shallow everywhere else.

[[Monte Carlo tree search]] (MCTS) needs only a simulator that you can copy and step from any state. It requires no evaluation function, no training, and can be stopped at any time. It repeats four phases:

![fig:mcts_phases] One simulation of MCTS. The tree grows by one node per simulation, and the result updates the statistics of every node on the path.

1. **Select.** From the root, descend by picking children according to a rule that balances value and uncertainty, until you reach a node with untried moves.
2. **Expand.** Add one new child.
3. **Evaluate.** Estimate its value, classically by playing random moves until the game ends.
4. **Back up.** Update visit counts and average values along the path, flipping the sign at each level in a two-player game.

The selection rule is the UCB bandit rule from Chapter 1, applied at every node. This version is called [[UCT]]:

$$
a = \operatorname{argmax}_a \left[ \bar{Q}(s,a) + c \sqrt{\frac{\ln N(s)}{N(s,a)}} \right]
$$

Here $\bar{Q}$ is the average result through that child, and $N$ counts visits. When the budget is spent, play the most visited move, which is a more robust choice than the one with the highest average. With enough simulations, UCT converges to the minimax move.

How much does thinking help? We let UCT, with no game knowledge whatsoever, play tic-tac-toe against a perfect opponent.

![fig:mcts_strength] Share of games that plain UCT loses to perfect play, by simulations per move (200 games per point, 95 per cent intervals). With optimal play from both sides the game is a draw.

With 5 simulations per move it loses 86 per cent of games. With 500 it loses 7.5 per cent, and with 1,500 only one game in 200. No learning took place. All of the improvement comes from computation at decision time.

> PITFALL
> Random rollouts are a poor evaluator in games where random play is meaningless. In a football game, random actions almost never score, so every rollout returns zero. The fix is a better evaluator: a scripted rollout policy, a hand-written heuristic applied after a few steps, or a learned value function.

## AlphaZero: search as a teacher

> INTUITION
> Your first instinct in a position is good, and your judgement after five minutes of thought is better. So practise until your instinct matches your considered judgement. Then think for five minutes starting from the improved instinct.

[[AlphaZero]] (Silver and colleagues, arXiv 1712.01815) combines MCTS with one network that outputs a policy prior and a value, $(p, v) = f_\theta(s)$. The network improves the search in two ways. The value replaces random rollouts, and the prior directs attention to plausible moves. The selection rule becomes [[PUCT]]:

$$
a = \operatorname{argmax}_a \left[ \bar{Q}(s,a) + c\, p(a \mid s) \frac{\sqrt{N(s)}}{1 + N(s,a)} \right]
$$

The search then improves the network. After a few hundred simulations, the visit counts form a policy $\pi^{\text{MCTS}}(a \mid s) \propto N(s,a)^{1/T}$ that is stronger than the raw prior. The network is trained on games of self-play to predict that policy and the eventual winner $z$:

$$
L(\theta) = \left( z - v_\theta(s) \right)^2 - \sum_a \pi^{\text{MCTS}}(a \mid s) \log p_\theta(a \mid s) + c \|\theta\|^2
$$

This is generalised policy iteration from Chapter 2 with search as the improvement operator. Notice how benign the learning problem is. There is no policy gradient, no bootstrapping and no importance weighting. It is supervised learning on targets that keep getting better.

```
loop:
    play games against yourself:
        at each move run N simulations of MCTS guided by f
        sample a move from the visit counts, store (s, visit counts)
        at the end, label all stored states with the result z
    train f on recent games: match visit counts and results
```

Two details keep it exploring: Dirichlet noise is mixed into the prior at the root, and moves early in the game are sampled rather than chosen greedily.

> KEY
> If you have a fast simulator that can be copied, and a game with perfect information and a modest number of moves, search plus learning is the strongest known approach. Plain MCTS is a respectable bot with very little code, and a learned value function and prior can be added later.

The same pattern of expensive inference, followed by distillation of the result into the fast policy, is called [[expert iteration]]. It appears in language models as well: sample many answers, keep the good ones, and train on them.

### When there are few simulations or many actions

AlphaZero's update is only an improvement when the search visits enough moves. With 16 simulations and 200 legal moves, the visit counts are mostly noise. Gumbel AlphaZero (Danihelka and colleagues, 2022) replaces the heuristics at the root by sampling candidate moves without replacement and allocating simulations through a tournament. The target is constructed so that the policy improves in expectation even with very few simulations. If your time limit per move is tight, use this variant.

For continuous actions, one can sample a small set of candidate actions from the policy at each node and search over those.

## Learning the simulator: MuZero

> INTUITION
> To plan a drive you do not need a photorealistic simulation of the streets. You need to know which turns lead where and how long they take. A model for planning only has to predict what matters for decisions.

What if you cannot copy the game state, or the rules are unknown? [[MuZero]] (Schrittwieser and colleagues, arXiv 1911.08265) learns a model in a latent space, using three functions. A representation network encodes observations, $h_0 = f_{\text{rep}}(o_{\le t})$. A dynamics network steps forward, $(r_k, h_k) = f_{\text{dyn}}(h_{k-1}, a_k)$. A prediction network outputs $(p_k, v_k) = f_{\text{pred}}(h_k)$. MCTS runs entirely on latent states.

The model is never asked to reconstruct observations. It is trained by unrolling a few steps along real trajectories, and requiring the predicted rewards, values and policies to match the observed rewards, bootstrapped returns and search policies. A latent state is good if it predicts these quantities, and nothing else is required of it.

The advantage is that the model ignores irrelevant detail, such as moving backgrounds. The disadvantage is that rewards and values are a thin training signal when reward is sparse. EfficientZero (2021) adds a self-supervised consistency loss, in the style of SimSiam, between the predicted latent state and the encoding of the actual next observation. With it, the agent exceeded average human performance on the Atari 100k benchmark, which allows about two hours of game experience.

## Learning in imagination: Dreamer

> INTUITION
> Instead of using a model to choose the next move, use it as a practice ground. Generate experience in your head, train an ordinary actor-critic on it, and act reactively at run time.

The Dreamer line learns a generative model of the environment and trains the policy inside it. This is the Dyna idea of Chapter 2 with a modern network. The world model has a recurrent state $h_t$ and a stochastic latent variable $z_t$. It is trained like a sequential VAE, to encode observations, to predict the next latent without seeing the observation, and to decode observation, reward and episode end:

$$
L = \mathbb{E}\left[ \sum_t -\log p(o_t, r_t \mid h_t, z_t) + \beta\, D_{\mathrm{KL}}\left( q(z_t \mid h_t, o_t) \,\|\, p(z_t \mid h_t) \right) \right]
$$

The policy and critic are then trained on imagined rollouts of about 15 steps, starting from states in the replay buffer, with λ-returns bridging the rest of the horizon. Short rollouts limit how far model errors can compound.

[[DreamerV3]] (Hafner and colleagues, arXiv 2301.04104) made this robust. The same hyperparameters work across more than 150 tasks, and it was the first algorithm to collect diamonds in Minecraft from scratch, without human data or curricula. Its techniques are worth borrowing even if you never build a world model:

- **Symlog transform**, $\text{sign}(x) \log(1+|x|)$, applied to targets of unknown scale.
- **Two-hot classification** over bins for rewards and values, as with the distributional critics in Chapter 3.
- **Return normalisation** by a running percentile range that scales large returns down but does not amplify small ones, so one entropy coefficient fits all tasks.
- **Free bits**, which stop minimising the KL once it is small enough.

| Method | Model | Uses it for | Suits |
| --- | --- | --- | --- |
| MCTS | Given | Decision-time search | Board games, fast simulators |
| AlphaZero | Given | Search in training and play | Two-player, perfect information |
| MuZero | Learned, value-focused | Search in training and play | Unknown rules, discrete actions |
| Dreamer | Learned, generative | Generating training data | Pixels, scarce samples |
| TD-MPC2 | Learned, latent | Short-horizon planning | Continuous control |

> PITFALL
> A planner optimises against its model, and an optimiser finds the errors in whatever it optimises. If the learned model wrongly believes that walking through a wall is possible, the planner will plan to walk through walls. Short horizons, ensembles that penalise disagreement, and constant refreshing with real data are the standard defences. We will meet the same phenomenon as reward hacking in Chapter 11.

## Should you plan?

Ask three questions. Can you step the true environment from an arbitrary state? How many times can you do so within the time allowed for a move? Does looking ahead a few steps reveal something that a reactive policy would miss?

In tactical games, where one precise sequence decides, search gives an advantage that reactive networks struggle to match. In fluid real-time control, a well-trained reactive policy is usually enough, and planning buys little for its cost. Hidden information breaks naive search altogether, because the value of a position depends on what the opponents believe (Chapter 9).

> BACKGROUND
> MCTS emerged in 2006, when Coulom, and Kocsis and Szepesvári, combined tree search with bandits, and it immediately transformed computer Go. AlphaGo added networks trained on human games in 2016. AlphaGo Zero and AlphaZero removed the human data.
>
> Large learned world models that generate playable video have since become a research field of their own. Whether agents trained inside them transfer reliably to the real target environment remains open, and the pitfall above is the reason to be careful.

## Summary

- MCTS allocates simulations by applying a bandit rule at each node. It needs a simulator that can be copied, and no training.
- Strength grows with simulations: in our toy test, losses to perfect play fell from 86 per cent to under 1 per cent.
- AlphaZero uses search as a policy improvement operator and trains a network on its results, which turns RL into supervised learning on improving targets.
- MuZero learns a model that predicts only reward, value and policy. Dreamer learns a generative model and trains a policy in imagination.
- Planners exploit model errors, so keep horizons short and data fresh.
- With perfect information and a fast simulator, try search first.
