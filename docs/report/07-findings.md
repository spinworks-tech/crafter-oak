# 7. Findings: what we claim after one week

*[← children vs adults](06-children-vs-adults.md) · [open threads →](08-open-threads.md)*

The cross-cutting conclusions, each earned in a specific chapter and holding
up across the others.

## On the benchmark (Q1)

**1. The option structure is worth more than the learning algorithm.**
Hand-written options: 16 achievements per life. A manager *learned from
achievement reward alone* over those options: 15, in DQN's exact budget —
double DQN's 7. With the workers learned too, the whole agent falls to 10
(8 with workers learned from scratch), once the workers are trained from
the states the manager calls them in; trained from a fixed fixture, it
reaches only 6-7, the human-per-episode level. The decomposition carries the agent; each
level you replace with learning costs what that level knew. (Chapters 3-5.)

**2. Sample efficiency is still a rout for the humans.** Adults reach 12
achievements in a ~5,000-step session. Our best learned agent spends 4.8M
worker steps plus 1M manager steps to approach the scripted row. Roughly
three orders of magnitude apart. (Chapter 4.)

## On human priors (Q2)

**3. Human data is a navigator's prior, not an engineer's.** It speeds every
skill that is about finding and approaching things, does nothing for
crafting, and never lowered a ceiling — human shallowness is a weak prior,
not a wrong one. (Chapter 4.)

**4. How you inject the prior matters more than the prior.** The same human
unlock order, as a fixed policy, costs 1.3 achievements and ties with random;
as the learned manager's initial policy, it cuts 40% off the early learning
in every seed at zero final cost. (Chapters 5.)

**5. Humanness and return pull apart, with a price tag.** Unconstrained RL
erases the human opening every time. Keeping it with a KL term costs
1.6 achievements. The most human-like agent of the project is the plain
behaviour-cloned manager — DQN's score with no environment steps at all.
(Chapter 5.)

![Achievements per life vs opening distance to adults, every agent](../media/charts/humanness_vs_score.png)

*Findings 4, 5 and 9 in one picture: score (up) against how human the
opening is (right; the humans themselves sit at ~0.32 by construction).
High scorers sit left, human-like openings sit low, and the upper-right
corner — adult-like play at a scripted-level score — is empty. The KL arm
and the adult-prior order are the closest anyone has come to both.*

## On behaviour (Q3)

**6. Score equality is not behaviour equality.** Agents that match or beat
humans on achievements still sleep when humans don't, die of thirst when
humans die fighting, press impossible recipes, pace back and forth, and
never idle. The one score humans dominate every agent on is information
gain — trying actions whose outcome you don't know. (Chapter 2, and every
agent's row since.)

**7. Reward design shows up in the corpse.** No death penalty → the manager
dies promptly once nothing is left to gain. An option that kills early and
pays late (`defeat_zombie`) is pruned forever. The failure modes were
readable from the death statistics before they were explained. (Chapter 5.)

## On children vs adults (Q4)

**8. Children choose like adults; they differ in execution, and the most
transferable part of that is idling.** An adult clone predicts children's
choices as well as a child clone. Cloning workers with idles kept reproduces
the human idle gap to the percentage point — but not the children's lower
depth or shorter lives, which remain unexplained by either level.
(Chapter 6.)

**9. An entropy objective buys the adult opening with no human data** — and
every exploration objective halves the score while farming its own
definition. (Chapter 6.)

**10. The paper's curve shapes describe the scores, not the explorers.**
"Entropy plateaus, empowerment grows" reproduces under a frozen policy.
(Chapter 6.)

## On method

**11. Fix the verdict rules before the run.** Every experiment's
pass/fail criteria were posted on its issue before training started. Several
tempting narratives died on contact (edit distance crowning the most rigid
agent as the most human; a "child-like" clone that was nothing of the sort).
The pre-registration is why the surviving claims above can be stated flatly.
