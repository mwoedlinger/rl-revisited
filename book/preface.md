# Preface

This book is for someone who once knew reinforcement learning, has worked in machine learning since, and wants it back. It assumes you followed a course based on Sutton and Barto, that gradients and expectations need no introduction, and that you would rather see one derivation done properly than five mentioned.

It has two goals. The first is practical: to be able to look at an unfamiliar game and know which methods are worth trying, in what order, and why. The second is to make the literature on post-training language models readable, from RLHF with PPO, through DPO, to GRPO and what came after it.

These goals fit together better than they might seem to. The clipped objective that trains a football bot also trains reasoning models. The baseline that makes GRPO work goes back to REINFORCE in 1992. The failures are shared too: agents exploit misspecified rewards, policies collapse to determinism before they have explored, and stale data poisons updates in both worlds.

## One thread through the book

Every algorithm here answers three questions:

1. **Where does the data come from?** From the current policy, an older one, a human, a simulator, or a learned model.
2. **What is the learning target?** A sampled return, a bootstrapped estimate, a search result, a preference, or a teacher.
3. **What keeps the update stable?** A small step, a target network, a clip, a KL penalty, or normalisation.

When a new paper appears, ask which of the three it changes. It is usually only one.

## How the book is organised

**Part I (Chapters 1 to 4)** rebuilds the foundations: Bellman equations, temporal-difference learning, deep value functions, and policy gradients. If your memory is good, read it quickly, but do not skip the derivation of the policy gradient in Chapter 4, because everything later rests on it.

**Part II (Chapters 5 to 8)** is the modern toolbox: PPO, off-policy actor-critics, planning with real and learned models, and what to do when reward is scarce.

**Part III (Chapters 9 and 10)** is about games. Chapter 9 covers what changes when other agents are learning too. Chapter 10 turns the whole toolbox into a procedure for approaching a game you have never seen.

**Part IV (Chapters 11 to 14)** covers language models: RLHF, DPO, GRPO and its successors, and the state of the field at the end of 2026.

Chapter 15 is reference material: notation, a cheat sheet, and an annotated reading list.

## About the evidence

Most curves in this book come from small experiments run for it, on toy problems chosen so that one mechanism is visible at a time. They show that an effect exists and why. They do not tell you how large it is at scale.

Claims about recent work come from the papers themselves, cited by arXiv number. The newest results, especially in Chapter 14, are often preprints reported only by their authors. The text says so where it matters.
