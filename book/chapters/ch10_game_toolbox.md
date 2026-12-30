# A Toolbox for Any Game

You are handed a game you have never seen and asked to build a bot. This chapter turns the previous nine into a procedure: diagnose the game, choose a method, make the design decisions that carry over between games, and debug methodically. It deliberately does not solve a particular game. The aim is that the first hour with any new one is spent on the right questions.

## Diagnose before you train

> INTUITION
> A doctor does not start with the treatment. Seven questions about a game rule out most of the methods in this book before any code is written.

1. **Can you copy the state?** If you can save, restore and step the game freely, you can search, reset to interesting situations, and label states with a planner. This is the most valuable property a game can have.
2. **What is hidden?** Fog of war, opponents' cards, simultaneous moves, or velocities missing from the observation. Hidden physical quantities call for memory. Hidden strategic information calls for mixed strategies.
3. **How random is it?** Randomness makes outcomes noisy, so you need larger batches and more evaluation games. It also helps exploration.
4. **What do actions look like?** Few and discrete, a large structured set, continuous, or several at once.
5. **How long is the game, in decisions?** Compare with $1/(1-\gamma)$. Also note when the first reward typically arrives.
6. **Who else is playing?** Nobody, one adversary, a team, or many independent players.
7. **How fast can you simulate, and how long may you think?** Steps per second determine the training algorithm. The time limit per move determines whether search at run time is an option.

Next, two measurements. Play a random policy for a thousand episodes and record how often it receives any reward. Then write the simplest scripted bot you can think of, and see how it does against random play. These numbers tell you whether exploration will be a problem, and give you the first fixed point for evaluation.

> KEY
> The scripted bot is not a throwaway. It is a baseline, a sparring partner, a source of demonstrations, a rollout policy for search, and your entry in the competition if everything else fails.

## Match the game to a method

> INTUITION
> Use the most specific advantage the game offers. If you can plan, plan. If you can simulate quickly, use brute force. Only if neither is possible do you need to be clever about data.

![fig:game_flow] A first choice of method. Read it as a starting point, not a verdict: hybrids are common, and many winning bots combine a learned policy with scripted rules and a little search.

The reasoning behind each branch is as follows.

**Perfect information and a state you can copy: search.** Plain MCTS needs no training. Improve it in order of effort: a better rollout policy, a hand-written evaluation function, a learned value function, then full AlphaZero. For small two-player games, alpha-beta search with a decent evaluation remains hard to beat.

**Strategic hidden information: aim for mixed strategies.** Use CFR if the game is small enough to enumerate, and self-play with an opponent pool and entropy regularisation otherwise.

**Fast simulation: PPO.** It is the most forgiving option, handles any kind of action, and extends to teams (MAPPO) and self-play. With a few discrete actions, PQN is a simple alternative.

**Slow simulation, continuous actions: SAC** with a normalised, wide critic.

**Slow simulation, few discrete actions: a DQN with the Rainbow additions**, or a world model if observations are images and you can afford the complexity.

**Almost no simulation: imitation**, or optimise the parameters of the scripted bot. A rule-based bot with ten tuned numbers, optimised by CMA-ES or Bayesian optimisation, is a serious competitor. It is also the approach that people with an ML background most often forget.

## The design choices that transfer

> INTUITION
> The learning algorithm sees only what you show it, can do only what you allow, and wants only what you pay for. Most of the performance is decided in these three interfaces.

### Observations

- **Use relative coordinates.** Express positions relative to the agent, or in the direction of attack, so that situations that are equivalent look equal. In computer vision terms, build in the equivariance instead of learning it by augmentation.
- **Exploit symmetry.** Mirror the field so that every agent always plays from left to right. This doubles the data and lets one network play both sides.
- **Normalise** everything to about unit scale, with running statistics where the range is unknown.
- **Include time and score.** The best strategy when leading with ten seconds to go is not the best strategy at kick-off. Without the clock in the observation, the problem is not Markov.
- **Add derived features** that would be tedious to learn, such as distances, angles to the goal or time to intercept. End-to-end purity is an academic virtue, not a competitive one.
- **Prefer state vectors to pixels** whenever you can get them. Training is often faster by orders of magnitude.

### Actions

- **Mask illegal actions** rather than penalising them.
- **Repeat actions.** Deciding every 4 to 8 frames shortens the horizon, makes exploration more coherent, and saves computation.
- **Raise the level.** "Move to this point" or "pass to player 3", executed by a small controller, is far easier to learn than motor commands. The cost is a ceiling on the finesse that the bot can reach.
- **Discretise** continuous actions into a few bins per dimension as a first attempt.

### Rewards

- **Start from the true objective**, win or loss, and ask whether it is seen often enough. If it is, stop there.
- **Otherwise add potential-based terms** that measure how good a position is. Keep their sum over an episode below the value of a win.
- **Anneal shaping** as the bot improves.
- **Look at the behaviour** after every change in the reward. A replay of ten games reveals exploits that no metric shows.

### Curriculum and opponents

- Begin with short games, favourable starting positions and weak opponents, and advance by success rate.
- Reset to randomised states instead of always the same kick-off. This costs one line and diversifies every batch.
- Introduce the opponent pool of Chapter 9 as soon as the bot beats your scripted baseline reliably.

### Networks

An MLP with two or three layers of 256 units is enough for most games with state vectors. Use attention over entities when their number varies, a small convolutional network for grids, and a recurrent layer or stacked observations when something is hidden. In RL, networks are usually limited by data and optimisation rather than capacity, except for off-policy critics (Chapter 6).

> EXAMPLE
> Five contrasting games, and how the diagnosis changes the approach.
>
> **A Connect-Four variant.** Perfect information, trivially copied, few moves. Start with MCTS or alpha-beta. If the time per move is tight, train a value network by self-play.
>
> **A grid-based survival game with one agent.** Discrete actions, fast if vectorised, sparse progress. PQN or PPO, a convolutional network, and an exploration bonus or saved-state resets if progress stalls.
>
> **A bluffing card game.** Hidden information, small. Tabular CFR on an abstracted game, and no neural network until the abstraction becomes the bottleneck.
>
> **A physics-based racing game.** Continuous control, dense reward from track progress. PPO with a fast simulator, SAC with a slow one. Reset to random points on the track.
>
> **Simplified 2D football.** Teams, sparse goals, moderate horizon. MAPPO with shared parameters, relative and mirrored observations, action repeat, a curriculum from short distances, then a pool of opponents. TiZero combined a similar curriculum with an opponent pool for the full 11-against-11 game, on 800 CPUs and two A100 GPUs over 45 days. A small-sided 2D version is far easier.

## Build in the right order

> INTUITION
> In supervised learning, a bug usually shows as a bad loss. In RL, a bug usually shows as an agent that learns, slightly worse than it should. You can only find such bugs if you never change two things at once.

1. **Environment.** Vectorise it early and test it hard. Replay a fixed sequence of actions twice and check for identical results. Verify that mirroring the state and actions mirrors the outcome.
2. **Baselines.** Random and scripted bots, and a tournament script that prints a matrix of results with confidence intervals.
3. **Known-good algorithm.** Use an established implementation, such as CleanRL or Stable-Baselines3, or check your own on CartPole first.
4. **The simplest version of the game that is still interesting.** One against a static opponent, a small field, short episodes. This should be learned quickly. If it is not, stop and debug.
5. **Scale up in steps,** one dimension at a time: field size, opponents, team size.
6. **Self-play and pool,** once it beats the scripted bot.
7. **Polish.** Tuning, longer training, search on top, rules for special situations.

### When it does not learn

Work through the pipeline from the front, because errors propagate forward.

| Symptom | Likely cause | First check |
| --- | --- | --- |
| Return flat from the start | Reward never seen | Count rewarded episodes per batch |
| Rises, then collapses | Updates too large | KL per update; lower the learning rate |
| Critic's explained variance near 0 | Value scale, missing information | Normalise returns; add time and score |
| Entropy drops to 0 early | Premature convergence | Raise entropy bonus; check advantage scale |
| Return rises, play looks wrong | Reward exploit | Watch replays; compare with win rate |
| Strong in training, weak in tournament | Overfitting to own style | Test against independent bots |
| Different seeds, different results | Too few seeds, unstable setup | Run at least 3 to 5 seeds |

Three tests find a large share of bugs. **Overfit one situation:** with a fixed start and an obvious best action, the policy should become nearly deterministic quickly. **Reward the trivial:** replace the reward by "move right" and see whether the agent does. **Check the log-probabilities:** in the first minibatch of the first PPO epoch, all ratios must be exactly 1. If they are not, the policy used in the update differs from the one that acted, often because of masking, normalisation or dropout.

> PITFALL
> Observation normalisation statistics are part of the policy. Freeze them for evaluation and ship them with the bot. A surprising number of bots fail on the day of the competition because their statistics were left behind.

## Squeezing out the last bit

Once a bot works, several additions are cheap compared with more training.

- **Average the weights.** An exponential moving average of the policy parameters is usually smoother and slightly stronger than the last iterate.
- **Search on top.** If the state can be copied, simulate a few candidate actions with your policy playing all sides, and choose the best by value. This one-step policy improvement often gives a visible gain.
- **Lower the temperature** at play time, unless the game rewards unpredictability. Test it, since the policy was trained with noise.
- **Test-time symmetry.** Average the policy over the mirrored observation.
- **Override rules** for rare but decisive situations that training seldom visits, such as the last second of a match.
- **Pick the submission by tournament** between checkpoints, not by training return. The last checkpoint is often not the best.

> BACKGROUND
> Reproducibility has been a sore point in RL for years. Henderson and colleagues ("Deep Reinforcement Learning That Matters", 2017) showed that random seeds alone can produce differences that look like algorithmic progress. Reporting several seeds, and robust aggregates such as the interquartile mean, has become good practice.
>
> A new possibility is to let a language model write and refine the scripted bot, or the reward function, with the game score as feedback. For small competitions this can be a remarkably strong baseline, and it combines well with everything above: a generated bot is another independent opponent for your pool.

## Summary

- Diagnose first: copyable state, hidden information, randomness, action type, horizon, other players, speed.
- Measure how often a random policy is rewarded, and write a scripted bot before training anything.
- Search if you can, use PPO if simulation is fast, off-policy methods if it is slow, imitation or parameter tuning if it is barely available.
- Observation, action and reward design usually matter more than the choice of algorithm.
- Grow the problem in steps, change one thing at a time, and debug from the front of the pipeline.
- Evaluate by tournament against independent opponents, with enough games to tell signal from noise.
