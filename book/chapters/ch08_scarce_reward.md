# When Reward Is Scarce

Every algorithm so far assumes that the agent sometimes sees a reward to learn from. In many interesting games it does not. A random football player will practically never score, so its policy gradient is zero, and no choice of optimiser helps. This chapter collects the ways out: explore more cleverly, change the reward, change the starting point, or learn from someone else.

## Why random exploration fails

> INTUITION
> To open a combination lock by random turns, you have to get every digit right in the same attempt. Remembering which prefixes you have already tried changes the problem from exponential to polynomial.

Consider a chain of $N$ states in which one action moves forward and the other moves back, and the only reward is at the far end. An agent acting at random needs $N$ correct choices in a row, with probability $2^{-N}$.

![fig:deep_sea] Episodes until the first reward on a chain of length N, on a logarithmic scale. Random dithering needs about 2 to the power N episodes. An agent with optimistic initial values needs a number that grows roughly quadratically.

At $N = 13$ the random agent needed about 8,000 episodes. An agent with optimistic values solved $N = 30$ in about 460, where random search would need a billion. The optimistic agent does nothing clever. It assumes that untried actions are worth 1, tries them, is disappointed, and passes the disappointment back through the Bellman equation. It is therefore drawn towards states from which something untried is still reachable. This is called [[deep exploration]]: planning to learn, over many steps.

### Bringing optimism to large state spaces

In a large state space every state is new, so we need a graded notion of novelty.

- **Count-based bonuses** add $\beta / \sqrt{N(s)}$ to the reward, with $N$ from hashes or density models.
- **Random network distillation** (RND) trains a network to predict the output of a fixed random network. The prediction error is large on unfamiliar inputs and falls with repeated visits, so it acts as a learned visit counter.
- **Curiosity** methods reward errors in predicting the next state. They can be captured by unpredictable noise: an agent in front of a television showing static will watch forever. RND avoids the worst of this, because its target is a deterministic function of the input.
- **Go-Explore** keeps an archive of interesting states, returns to one, and explores from there. If your simulator can restore saved states, this is simple and very strong.

Bonuses change the objective. Keep a separate value function for the intrinsic reward, and reduce the bonus as the real reward begins to flow.

## Shaping the reward

> INTUITION
> Children learn football by first learning to run towards the ball. Intermediate praise speeds learning, and also risks teaching them that touching the ball is the point of the game.

[[Reward shaping]] adds hand-designed intermediate signals. It is the most used and most abused tool in applied RL. The danger is well documented: a boat-racing agent learned to circle in a lagoon collecting bonus targets, and never finished the race.

One form of shaping is provably safe. Ng, Harada and Russell (1999) showed that for any function $\Phi$ of the state, adding

$$
F(s, s') = \gamma\, \Phi(s') - \Phi(s)
$$

leaves the optimal policy unchanged. The proof is another telescoping sum. Along any trajectory, the shaped return is

$$
\sum_{t=0}^{T-1} \gamma^t \left( r_t + \gamma \Phi(s_{t+1}) - \Phi(s_t) \right) = \sum_{t=0}^{T-1} \gamma^t r_t + \gamma^T \Phi(s_T) - \Phi(s_0)
$$

The term $\Phi(s_0)$ does not depend on the actions, and the terminal term vanishes if we define $\Phi = 0$ in terminal states. All policies are shifted by the same constant, so their ranking is preserved.

The best potential would be $\Phi = V^*$, for which the greedy choice is correct after a single step. So a potential is a guess at the value function, and that is the right way to design one: ask how good a position is, not which actions you would like to see.

> EXAMPLE
> For a football game, compare two shaping terms. "Reward 0.01 for each step in possession" is not a potential difference, and the agent may learn to hold the ball in a corner for the whole match. "Potential equal to minus the distance from ball to goal" pays for progress and charges the same amount for retreat, so going round in circles earns nothing.

In competitions, shaping that is not potential-based is still useful early in training. Anneal it to zero, so that the final policy is trained on what is actually scored. And always track the true objective separately from the training reward.

## Curricula: change the starting point

> INTUITION
> If the goal is too far away to be found, start closer to it.

Changing the distribution of tasks or initial states is often more effective, and less dangerous, than changing the reward.

- **Reverse curriculum.** Start episodes near success, for instance with the ball in front of an open goal, and move the start backwards as the agent masters each stage.
- **Difficulty levels.** Begin with weak or few opponents, small maps, short games. Advance when the success rate passes a threshold.
- **Automatic curricula.** Sample tasks where learning progress is greatest, which usually means those with intermediate success rates. A task that always succeeds or always fails teaches nothing.

The last point can be made quantitative. For a binary outcome with success probability $p$, the variance of the reward is $p(1-p)$, largest at $p = 1/2$ and zero at both ends. Without variance there is no advantage, and without advantage there is no gradient. The same reasoning makes language model training filter out prompts that are always or never solved (Chapter 13).

TiZero (Lin and colleagues, arXiv 2302.07515) shows curriculum and self-play at scale. It learned the full 11-against-11 mode of Google Research Football without demonstrations. Training started close to the goal against weak opponents, and moved through ten difficulty levels whenever performance passed a threshold.

> KEY
> When nothing is learned, the first question is not which algorithm to use. It is how often a random policy receives an informative reward. If the answer is less than about once per batch, fix that first, by curriculum, shaping or demonstrations.

## Imitation learning

> INTUITION
> A learner driver who has only watched perfect driving has never seen how to recover from a skid. The first small mistake leads somewhere the lessons never covered.

[[Behaviour cloning]] trains a policy by supervised learning on expert state-action pairs. It is simple, often works well, and has one structural weakness. Training states come from the expert, test states from the learner, and small errors push the learner into unfamiliar states where it makes larger ones.

Suppose the clone errs with probability $\varepsilon$ per step on the expert's distribution. In the worst case, after the first error it stays lost and pays a cost of 1 per step for the rest of an episode of length $T$. An error at step $t$ costs up to $T-t$, so the expected total cost is of order

$$
\sum_{t=1}^{T} \varepsilon\, (T - t) \approx \frac{\varepsilon T^2}{2}
$$

The quadratic dependence on the horizon is the signature of [[compounding error]].

[[DAgger]] (Ross and colleagues, 2011) fixes it by changing where the data comes from. Run the learner, ask the expert what it would have done in the states the learner actually reached, add those labels to the dataset, and retrain. The learner now trains on its own distribution, and if the expert can recover from mistakes, the error grows only linearly in $T$.

DAgger needs an expert that can be queried anywhere. For human experts that is laborious. For a scripted bot, a slow search algorithm or a larger neural network, it is free. This is an underrated trick for competitions: if you can write a slow, strong planner, you can distil it into a fast policy. The same idea, applied to language models with a bigger model as the expert, is on-policy distillation, one of the main themes of Chapter 14.

In practice, demonstrations are most useful as a starting point. Clone first, then fine-tune with RL, adding a KL penalty towards the clone so that the policy does not forget everything in its first noisy updates. AlphaStar did this for StarCraft, and RLHF does it for language models.

## Offline RL

> INTUITION
> Learning only from a logbook is hard for a specific reason. You can form the belief that some untried action would have been wonderful, and nothing will ever correct you.

[[Offline RL]] learns from a fixed dataset with no further interaction. Running SAC or DQN on such data usually fails badly. The Bellman target queries $Q$ at actions that the dataset never contains, errors there are not corrected by experience, and the maximum seeks out precisely the overestimated ones.

The remedies all enforce caution in some way:

- **Constrain the policy.** TD3+BC adds a behaviour cloning term to the actor loss. It is one line and a strong baseline.
- **Penalise the values.** CQL pushes down $Q$ for actions the policy likes and pushes it up for actions in the data.
- **Never ask about unseen actions.** IQL estimates an upper expectile of $Q$ over dataset actions, which approximates a maximum within the data.
- **Treat it as sequence modelling.** Decision Transformer predicts actions conditioned on the desired return.

When does offline RL beat plain cloning? Mainly when the data is mixed in quality and contains good segments that can be stitched together. With data from a single good expert, cloning is hard to beat. A robust middle way is to weight cloning by exponentiated advantages, $\exp(A/\beta)$, the familiar tilt from Chapter 4.

If you have both a dataset and a simulator, combine them. Filling half of every batch from the demonstrations and half from fresh experience works well with a normalised critic, and is easy to implement.

> BACKGROUND
> The exploration problem is well understood in tabular settings, where optimism and posterior sampling achieve near-optimal regret. In deep RL the gap between theory and practice remains wide, and simple entropy bonuses with enormous amounts of data are still the most common approach.
>
> For language models, pretraining largely solves exploration: a pretrained model produces plausible attempts from the start. That may be the best way to understand why RL on language models works at all. It is also a limit, because behaviour that the pretrained model never samples cannot be reinforced (Chapter 14).

## Summary

- Random exploration needs time exponential in the length of the required sequence. Optimism makes it polynomial.
- Novelty bonuses extend optimism to large state spaces. Resetting to saved states is even better when possible.
- Potential-based shaping, $\gamma\Phi(s') - \Phi(s)$, preserves the optimal policy. Other shaping should be annealed away.
- Curricula keep success rates intermediate, where the learning signal is strongest.
- Behaviour cloning suffers from compounding error, quadratic in the horizon. DAgger makes it linear by labelling the learner's own states.
- Offline RL fails through overestimation of unseen actions. Good methods stay close to the data.
