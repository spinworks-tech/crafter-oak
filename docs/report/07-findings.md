# 7. Findings

*[← children vs adults](06-children-vs-adults.md) · [open problems →](08-open-threads.md)*

The conclusions, grouped by the question they answer, each with the chapter it
comes from.

## On the benchmark (Q1)

**1. The two-level structure with hand-picked skills is ahead of flat DQN,
including when both levels are learned.** Both levels hand-written: 16
achievements per life, against DQN's 7. Learned manager, hand-written workers:
15 (median; mean 13.7), in DQN's budget. Both learned: 9.3 with human data and
9.6 without (means; DQN 6.7), on 5.8 times DQN's steps. The workers are the
weaker learned level. (Chapters 3-5.)

**2. Humans learn from far less experience.** Adults reach 12 achievements
over a session of about 5,000 steps. The learned workers needed 4.8M steps,
about 1,000 times as much, plus human data, and the agent built from them
reaches 12 per life. With both levels learned the total is 5.8M steps.
(Chapters 4, 5.)

## On human priors (Q2)

**3. For workers, human data helps with finding things, not with
crafting.** It speeds up skills that consist of locating and approaching a
target, adds nothing to crafting, and made no worker worse, although humans
themselves rarely got deep into the game. (Chapter 4.)

**4. For the manager, how human data is used decides whether it helps.**
Followed as a fixed order, human choices cost 1.3 achievements and are no
better than a random order. Used as the starting point for RL, they save about
40% of the steps to 10 achievements and cost nothing at the end.
(Chapter 5.)

**5. Behaving like a human and scoring highly pull apart.** Left alone, RL
erases the human opening. Holding on to it costs 1.6 achievements. The most
human-like agent is the manager that only imitates: it scores as much as DQN
with no RL at all. (Chapter 5.)

![Achievements per life vs opening distance to adults, every agent](../media/charts/humanness_vs_score.png)

*Figure: findings 4, 5 and 10 in one plot. Higher is a better score; further
right is an opening more like the adults' (the humans themselves sit at about
0.32). The top-right corner, human-like and high-scoring together, is empty.
The nearest points are the fixed human order and RL with the penalty.*

**6. Once both levels are learned, human data no longer raises the score.**
Workers initialised from human play lead by 2.5 achievements under the
hand-written manager. Under a learned manager the two worker sets are level
(difference −0.3, 95% interval −1.7 to +1.1). (Chapter 5, #16.)

## On behaviour (Q3)

**7. Matching the score does not mean matching the behaviour.** DQN scores
above adults per life yet sleeps where they do not, dies of thirst
where they die fighting, presses recipes that cannot work, and revisits
ground at twice their rate. Scripted OaK scores far above them and still
never idles. Information gain, from trying things with unknown outcomes, is
the score on which humans stay ahead of every agent. (Chapters 2-3.)

**8. The learned manager's failures follow from its reward.** With no penalty
for dying, it lets itself die once nothing more can be scored. A skill that
costs something before it first pays off (`defeat_zombie`) is dropped for
good. Over learned workers the manager likewise almost never chooses
`defeat_skeleton`. (Chapter 5.)

## On children vs adults (Q4)

**9. Children choose goals like adults; the difference is in carrying them
out, and idling is the part that can be reproduced.** A model of adult choices
predicts children as well as a model of their own. Imitating each group's
button presses, idling included, reproduces the idle gap between them, but not
the children's shallower and shorter lives, which remain unexplained.
(Chapter 6.)

**10. Rewarding variety produces the adult opening with no human data.** A
manager rewarded for state entropy opens the way adults most often do. All
three exploration rewards also cut the score from 15 to 7-9, because the agent
repeats whatever inflates the measure. (Chapter 6.)

**11. The shapes of the paper's exploration curves come from the scores, not
the explorers.** They appear even for an agent that has stopped learning.
(Chapter 6.)

## On method

**12. The rules for judging each experiment were fixed before it ran,** and
posted on its issue. Some expected results did not survive them, for example
that a manager imitating children would play like a child. (All chapters.)

## On planning

**13. An accurate option model does not help by itself; how it is used
decides.** A value learner planning one choice ahead with the model was no
faster than PPO and fell into repeating a free option (#17). The PPO manager
trained on lives imagined through the same model reached 8.9 achievements in
100k steps, against 6.4 without and 9.6 for PPO at 1M (#18). (Chapter 5.)

**14. The model is worth about 1.5 to 2.4 achievements at 100k steps; updating
more is worth about as much again.** Simply updating PPO more often on its real
data gives roughly half of the gain. On ten new seeds, imagined lives beat that
control by +2.4 [+1.4, +3.4] over hand-written workers and +1.5 [+0.7, +2.2]
over learned ones, in every seed. (Chapter 5, #18, #19.)

## On skill discovery

**15. Without the hand-picked skills the agent keeps 59% of its score and loses
everything behind the first tool.** Skills generated one per observed feature,
with no start conditions or button restrictions, give 5.2 achievements per life
against 8.9 at the same 4.9M steps. Shallow skills are learned as well as the
hand-picked ones; the wood pickaxe is rarely made, and nothing that needs it is
learned. Using the option model as a learned start condition removes most of
the wasted steps but closes only 15% of the gap. (Chapter 5, #20, #21.)

**16. Teaching the deep skills is not enough: the manager has to find their
order.** With worker start states balanced over what the agent holds, the
"more stone" worker succeeds in 37% of training attempts instead of 3%. The
score stays at 5.0 against 5.2, because the manager, retrained from nothing
for 100k steps each round, never calls that skill. (Chapter 5, #22.)
