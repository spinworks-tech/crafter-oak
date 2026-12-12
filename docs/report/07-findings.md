# 7. Findings

*[← children vs adults](06-children-vs-adults.md) · [open problems →](08-open-threads.md)*

The cross-cutting conclusions, each with the chapter it derives from.

## On the benchmark (Q1)

**1. The option structure contributes more than the learning algorithm.**
Hand-written options: 16 achievements per life. A manager learned from
achievement reward alone over those options: 15, in DQN's exact budget,
against DQN's 7. With the workers learned as well, the agent reaches 10
(8 with workers learned from scratch) once the workers are trained from
the states the manager calls them in; trained from a fixed fixture it
reaches only 6-7, the human-per-life level. Each hand-written level
replaced by a learned one costs what that level encoded. (Chapters 3-5.)

**2. Humans remain far more sample-efficient.** Adults reach 12
achievements in a session of about 5,000 steps. The best learned agent
spends 4.8M worker steps plus 1M manager steps to approach the scripted
row: roughly three orders of magnitude more experience. (Chapter 4.)

## On human priors (Q2)

**3. Human data helps search, not manipulation.** It accelerates every
skill that consists of locating and approaching a target, contributes
nothing to crafting, and lowered no ceiling: human shallowness acts as a
weak prior, not a wrong one. (Chapter 4.)

**4. The injection method matters more than the prior.** The same human
unlock order, used as a fixed policy, costs 1.3 achievements and is
indistinguishable from a uniform order; used as the learned manager's
initialisation, it removes about 40% of the steps to 10 achievements in
every seed at no final cost. (Chapter 5.)

**5. Human-likeness and return conflict, at a measurable cost.**
Unconstrained RL removes the human opening in every arm tested. Retaining
it with a KL term costs 1.6 achievements. The most human-like agent in
the report is the plain behaviour-cloned manager: DQN's score with no
environment steps. (Chapter 5.)

![Achievements per life vs opening distance to adults, every agent](../media/charts/humanness_vs_score.png)

*Figure: findings 4, 5 and 9 in one plot. Score (vertical) against
opening distance to adults (horizontal; the humans sit at about 0.32 by
construction). High scorers sit left, human-like openings sit low; the
upper-right region, human-like play at a scripted-level score, is empty.
The KL arm and the adult-prior order are the closest points so far.*

## On behaviour (Q3)

**6. Equal score does not imply equal behaviour.** Agents that match or
exceed humans on achievements still sleep where humans do not, die of
thirst where humans die fighting, press impossible recipes, revisit cells
at twice the human rate, and never idle. The one score on which humans
exceed every agent is information gain: trying actions whose outcome is
unknown. (Chapter 2, and each later agent's profile.)

**7. Failure modes follow the reward specification.** With no death
penalty, the manager dies promptly once nothing further can be scored. An
option whose cost precedes its first payoff (`defeat_zombie`) is pruned
permanently. Both failures were visible in the death statistics before
they were explained. (Chapter 5.)

## On children vs adults (Q4)

**8. Children choose like adults; the groups differ in execution, and
the transferable component of that difference is idling.** An adult clone
predicts children's choices as well as a child clone with matched data.
Cloning workers with the idles kept reproduces the human idle gap to
within measurement error, but not the children's lower depth or shorter
lives, which neither cloned level explains. (Chapter 6.)

**9. An entropy objective produces the adult opening with no human
data.** Every exploration objective also reduces the score from 15 to
7-9 by looping on what inflates its own measure. (Chapter 6.)

**10. The paper's curve shapes describe the scores, not the explorers.**
Entropy plateauing while empowerment grows reproduces under a frozen
policy. (Chapter 6.)

## On method

**11. Verdict criteria were fixed before each run.** Every experiment's
pass/fail rules were posted on its issue before training started.
Several plausible narratives did not survive this (edit distance rating
the most rigid agent as the most human; a "child-like" clone that was
not); the pre-registration is what allows the claims above to be stated
without qualification. (All chapters.)
