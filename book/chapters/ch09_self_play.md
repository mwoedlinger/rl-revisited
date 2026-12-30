# Self-Play and Multi-Agent Learning

Put a second learner into the environment and the foundations shift. The dynamics each agent faces now depend on what the others do, and the others are changing. "Optimal" loses its meaning, because the best policy depends on the opponent. This chapter covers what to aim for instead, why the obvious training loop can run in circles, and how teams learn to cooperate.

## What are we looking for?

> INTUITION
> There is no best way to play rock-paper-scissors against everyone. There is only a way of playing that nobody can take advantage of.

In a two-player zero-sum game, one player's gain is the other's loss. The solution concept is the [[Nash equilibrium]], a pair of policies in which neither side can gain by deviating alone. Von Neumann's minimax theorem says that in finite zero-sum games

$$
\max_{\pi_1} \min_{\pi_2} u(\pi_1, \pi_2) = \min_{\pi_2} \max_{\pi_1} u(\pi_1, \pi_2)
$$

so an equilibrium strategy guarantees at least the value of the game against any opponent, however clever. The distance from this ideal is the [[exploitability]]: how much a perfect adversary who knows your policy could win beyond the value of the game.

Two consequences matter in practice. Equilibrium strategies are often stochastic, as in rock-paper-scissors or poker, so the guarantee of an optimal deterministic policy from Chapter 1 is lost. And an equilibrium does not lose, but neither does it punish weak opponents. Against a player who always chooses rock, the equilibrium player draws on average, while you should play paper.

> KEY
> Decide early whether you need to be hard to exploit or good at exploiting. In a round-robin tournament against bots written by colleagues, beating weak opponents by a large margin can matter more than being safe against a perfect one.

With more than two players, or with partly aligned interests, equilibria still exist but lose their guarantee. There may be many, and playing your part of one while others play theirs of another promises nothing. Here theory offers little, and empirical evaluation against a varied population is the only guide.

## Why naive self-play can go in circles

> INTUITION
> You learn to beat your current self. Your new self then learns to beat that, and so on. In chess, each version is truly better. In rock-paper-scissors you end up where you began, having learnt nothing.

In [[self-play]] an agent trains against copies of itself. It is a wonderful idea: the opponent is always at the right level, so it creates an automatic curriculum. It works reliably in games that are mostly [[transitive]], where being better against one opponent means being better against all.

Many games have a cyclic component as well: rush beats greed, defence beats rush, greed beats defence. Then the latest policy may beat its predecessor and lose to an ancestor. We can see this in the smallest example. Let two softmax policies play rock-paper-scissors and both improve by the natural gradient step of Chapter 4.

![fig:rps] Self-play in rock-paper-scissors. Left: the policy spirals outwards from its start (dot) instead of settling at the equilibrium (star). Right: the exploitability of the latest policy grows, while that of the time-averaged policy falls towards zero.

The policy never converges. In continuous time it would orbit the equilibrium, and with finite steps it drifts outwards. Each player chases the other for ever. But the average over time of all policies played approaches the equilibrium. In our run, the exploitability of the average fell below 0.01, while that of the latest policy rose to around 0.8.

This is a general fact. If each player uses a no-regret algorithm, meaning its average loss compared with the best fixed action goes to zero, then the averaged strategies in a zero-sum game converge to equilibrium. The proof takes two lines: add up the two players' regrets, and notice that the payoffs cancel, leaving exactly the exploitability of the averages.

> KEY
> In cyclic games the last policy is not the product of training. The population is. Everything that follows is a practical way of learning against, or deploying, a mixture of past policies.

## Opponent pools and leagues

> INTUITION
> A boxer who only spars with one partner becomes a specialist in that partner. A good gym has many partners, including retired champions and someone whose only job is to find the holes in your guard.

![fig:league] Training against a population. The learner is periodically frozen into the pool. Opponents are sampled with emphasis on those it does not yet beat.

**Fictitious self-play** trains against opponents sampled uniformly from the whole history of past policies. This approximates learning a best response to the average, which is the quantity that converges.

**Prioritised fictitious self-play** (PFSP) samples more intelligently. If $x_m$ is the learner's win rate against opponent $m$, select $m$ with probability proportional to $f(x_m)$. The choice

$$
f_{\text{hard}}(x) = (1 - x)^p
$$

focuses on opponents that still win, while $f(x) = x(1-x)$ focuses on those of similar strength, which is the curriculum argument from Chapter 8 again. TiZero used the hard version with $p=2$.

A **league**, as in AlphaStar for StarCraft II, adds specialists. Main agents train against everyone. Main exploiters train only against the current main agents, looking for weaknesses, and are periodically reset. League exploiters look for weaknesses of the entire population. The exploiters need not be strong in general. Their purpose is to make the main agents robust.

A more formal version is [[policy-space response oracles]] (PSRO). Keep a set of policies, compute the matrix of results between all pairs, solve that small matrix game for its equilibrium mixture, train a new best response to the mixture, add it, and repeat.

For a project of moderate size, a simple recipe captures most of the benefit:

```
pool = [scripted bots, imitation policy]
loop:
    for each parallel match:
        with prob 0.5: opponent = current policy (self-play)
        otherwise:     opponent = sample from pool, weight (1 - winrate)^2
    update the learner with PPO (only on the learner's own data)
    every k updates, or when win rate vs pool > 70%:
        add a frozen copy of the learner to the pool
```

> PITFALL
> Keep some scripted or otherwise independent bots in the pool. A population descended from one ancestor shares its blind spots. All its members may agree never to use the left wing, and none will learn to defend it. This is the most common way in which strong self-play agents lose to a naive human.

## Learning in teams

> INTUITION
> When a team scores, who deserves the credit? If everyone is praised equally, the player who stood still learns that standing still wins matches.

With several cooperating agents, a single controller over the joint action would be ideal, but its action space grows exponentially with the size of the team. At the other extreme, each agent can learn alone and treat its teammates as part of the environment ([[independent learning]]). That is simple, but the environment then changes as the others learn.

The standard compromise is [[centralised training with decentralised execution]] (CTDE). During training in a simulator we may use any information, including the full state and the observations of all agents. At execution, each agent's policy sees only its own observation.

**MAPPO** (Yu and colleagues, arXiv 2103.01955) is the simplest instance: PPO with a policy that sees local observations, and a critic that sees global information. The critic only provides the baseline and is not needed at execution. Contrary to earlier belief, this performs competitively with more elaborate off-policy methods in most common benchmarks. The authors' recommendations are concrete: normalise the value targets, give the critic both global and agent-specific features, use at most 10 epochs in difficult environments and avoid splitting data into minibatches, keep the clip range below 0.2, and use large batches.

**Value decomposition**, such as VDN and QMIX, learns a joint value that is a monotone function of per-agent values:

$$
\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0 \quad \text{for all } i
$$

Monotonicity ensures that each agent can maximise its own $Q_i$ and the joint action is still the maximum of $Q_{\text{tot}}$. Not every game can be represented like that.

**Counterfactual baselines** address the credit question directly. Compare the team value with what it would have been, had agent $i$ acted differently while all others stayed the same. This removes the contributions of the teammates from the signal.

Useful practical choices for homogeneous teams are:

- **Share parameters** between agents, with an identity or role as an extra input. Every match then provides experience for one network from each player.
- **Represent entities, not slots.** Encode each player and the ball as a token and use attention or pooling, so the policy is indifferent to the order of teammates and can handle varying numbers.
- **Mix individual and team reward** at the start, and shift towards pure team reward. OpenAI Five called this parameter "team spirit" and raised it during training.

> NOTE
> Parameter sharing with a symmetric observation can make all agents do the same thing, such as everyone chasing the ball. An identity input, distinct starting roles, or a sampled latent variable breaks the symmetry.

## Hidden information

> INTUITION
> In chess, a position has a value. In poker, a hand does not, because its value depends on what your past bets have told the opponent and what they believe you would have done with other hands.

Naive search fails in games with hidden information. Sampling possible hidden states, solving each as if it were fully visible, and averaging the result leads to [[strategy fusion]]: the planner assumes it will be able to act differently in situations that it cannot actually tell apart.

The classic solution is [[counterfactual regret minimisation]] (CFR). At every information set, keep the accumulated regret $R(a)$ for not having played each action, and play in proportion to positive regret:

$$
\pi(a) = \frac{\max(R(a), 0)}{\sum_b \max(R(b), 0)}
$$

The averaged strategy converges to equilibrium in two-player zero-sum games. CFR and its variants, combined with search over belief states, produced superhuman poker programs. For small card games you can run tabular CFR directly, and for medium ones, group similar situations first.

For larger games, a recurrent policy trained with PPO against a pool of opponents is a reasonable start. Keep a healthy entropy bonus, since the solution is mixed and determinism is exploitable. DeepNash (2022) reached expert human level at Stratego without any search. It used regularised learning dynamics, adding a penalty relative to a slowly moving reference policy, which turns the spiral of the figure above into convergence.

## Measuring progress

> INTUITION
> When everyone improves together, a win rate of 50 per cent against yourself says nothing. You need fixed points outside the loop.

[[Elo]] ratings condense results into one number per player. The expected score of player A against B is

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

A 200-point lead means about a 76 per cent expected score. TrueSkill extends the idea to teams and keeps an uncertainty for each rating.

One number per player assumes transitivity. In a cyclic game, ratings depend on who happens to be in the pool, and you can inflate yours by adding opponents you beat. Look at the full matrix of results, not only the ratings, and track the worst match-up as well as the average.

Mind the statistics too. The standard error of a win rate near one half is $0.5/\sqrt{n}$. Distinguishing 55 from 50 per cent with two standard errors takes about 400 games. Many reported improvements in hobby projects are noise from 20 matches.

> BACKGROUND
> Self-play goes back to Samuel's checkers program in the 1950s. TD-Gammon, AlphaZero, OpenAI Five, AlphaStar and Pluribus mark its course since then. Common to the largest of these is that the algorithm at the core was familiar, while the effort went into scale, opponent diversity and infrastructure.
>
> Self-play for language models is an active field, with debating, proposer-solver and adversarial set-ups in which one model writes problems for another. The difficulty is to find a game in which winning requires getting better at something that we care about.

## Summary

- In zero-sum games the target is low exploitability, and equilibrium strategies may have to be random.
- Pure self-play can cycle. In rock-paper-scissors the latest policy diverges while the average converges.
- Train against a pool of past policies weighted towards difficult opponents, and include independent bots.
- For teams, use shared parameters, decentralised actors and a centralised critic. MAPPO is a strong baseline.
- Hidden information calls for mixed strategies. Use CFR for small games, and recurrent PPO with a pool for larger ones.
- Judge progress against fixed opponents, by the full matrix of results, with several hundred games per comparison.
