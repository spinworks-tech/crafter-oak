"""Summary charts for the report (docs/media/charts/).

Static PNGs for GitHub markdown. One color per entity class in every chart:
humans orange, baseline agents (DQN family, random) blue, our OaK agents
aqua; in worker charts the same orange/blue split marks human-seeded vs
blank-slate arms. Palette and mark rules follow the dataviz method (three
slots, validated all-pairs; values are direct-labeled because orange and
aqua sit under 3:1 on white).

Numbers are pasted from the run write-ups, with the source next to each
block; regenerate after a result changes.

    .venv/bin/python scripts/make_charts.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path('docs/media/charts')

HUMAN = '#f47230'   # humans, and human-seeded arms
BASE = '#257de0'    # baseline agents (DQN family, random), and blank-slate arms
OAK = '#00b894'     # our OaK agents
INK = '#191919'
INK2 = '#666666'
GRID = '#e7e7e7'
AXIS = '#c2c2c2'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 9,
    'text.color': INK,
    'axes.edgecolor': AXIS,
    'axes.labelcolor': INK2,
    'xtick.color': INK2,
    'ytick.color': INK2,
    'axes.titlecolor': INK,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'svg.fonttype': 'none',
})


def style(ax, xgrid: bool = True):
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color(AXIS)
    if xgrid:
        ax.grid(axis='x', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(name)


def legend(ax, items, loc='lower right'):
    handles = [plt.Line2D([], [], marker='s', linestyle='', markersize=7, color=c, label=l)
               for l, c in items]
    ax.legend(handles=handles, loc=loc, frameon=False, fontsize=8,
              labelcolor=INK2, handletextpad=0.3, borderaxespad=0.2)


# -- 1. Q1 headline: achievements per life ------------------------------------
# progress.md status table; #12 rows from learning/bc_workers (manager starts + map summary).

def q1_achievements():
    rows = [  # label, median, q1, q3, class
        ('scripted OaK', 16, 15, 16, OAK),
        ('learned manager (flat), scripted workers', 15, 14, 15, OAK),
        ('both levels learned, scratch workers', 11, 8, 12, OAK),
        ('both levels learned, BC + RL workers', 10, 7, 12, OAK),
        ('learned OaK, BC + RL workers', 12, 9, 13, OAK),
        ('learned OaK, scratch workers', 8, 6, 11, OAK),
        ('DQN extrinsic (1M steps)', 7, 6, 8, BASE),
        ('adults, per life', 5, 4, 7, HUMAN),
        ('DQN NovelD', 4, 2, 6, BASE),
        ('children, per life', 4, 2, 6, HUMAN),
        ('random', 3, 1, 3, BASE),
        ('DQN APT', 0, 0, 1, BASE),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.1))
    y = range(len(rows))[::-1]
    for yy, (label, med, q1, q3, color) in zip(y, rows):
        ax.barh(yy, med, height=0.58, color=color)
        ax.plot([q1, q3], [yy, yy], color=INK, linewidth=1.2, solid_capstyle='butt')
        ax.text(max(med, q3) + 0.25, yy, f'{med}', va='center', color=INK, fontsize=9)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0, 17.6)
    ax.set_xlabel('achievements per life — median (bar) and quartiles (line), 40 episodes × 3 seeds')
    ax.set_title('Q1: achievements per life, every agent and group', loc='left', fontsize=11)
    style(ax)
    legend(ax, [('ours (OaK)', OAK), ('paper baselines', BASE), ('humans', HUMAN)])
    save(fig, 'q1_achievements.png')


# -- 2. The paper's exploration scores (ch2 table, #4) -------------------------

def exploration_metrics():
    groups = ['random', 'APT', 'NovelD', 'DQN extrinsic', 'children', 'adults', 'scripted OaK']
    colors = [BASE, BASE, BASE, BASE, HUMAN, HUMAN, OAK]
    data = {
        'state entropy (nats)': [1.77, 3.00, 3.64, 3.78, 3.88, 4.96, 4.95],
        'information gain': [0.14, 0.14, 0.20, 0.18, 0.40, 0.41, 0.16],
        'empowerment (bits)': [39, 93, 151, 188, 80, 269, 570],
    }
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), sharey=True)
    y = range(len(groups))[::-1]
    for ax, (title, vals) in zip(axes, data.items()):
        for yy, v, c in zip(y, vals, colors):
            ax.barh(yy, v, height=0.58, color=c)
            ax.text(v + max(vals) * 0.02, yy, f'{v:g}', va='center', color=INK2, fontsize=8)
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.set_xlim(0, max(vals) * 1.18)
        style(ax)
    axes[0].set_yticks(list(y), groups)
    fig.suptitle('Exploration scores per group, per-participant medians (#4)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, 'exploration_metrics.png')


# -- 3. Behaviour profiles (ch2 table, #5) -------------------------------------

def behaviour_profile():
    groups = ['adults', 'children', 'DQN extrinsic', 'random', 'scripted OaK']
    colors = [HUMAN, HUMAN, BASE, BASE, OAK]
    data = {
        'idle (% of steps)': [38, 45, 2, 42, 0],
        'asleep (% of steps)': [0, 0, 17, 19, 20],
        'failing recipe presses (%)': [2, 2, 19, 20, 1],
        'revisit rate': [0.18, 0.19, 0.37, 0.47, 0.25],
    }
    fig, axes = plt.subplots(1, 4, figsize=(10.8, 2.3), sharey=True)
    y = range(len(groups))[::-1]
    for ax, (title, vals) in zip(axes, data.items()):
        for yy, v, c in zip(y, vals, colors):
            ax.barh(yy, v, height=0.58, color=c)
            ax.text(v + max(vals) * 0.03, yy, f'{v:g}', va='center', color=INK2, fontsize=8)
        ax.set_title(title, loc='left', fontsize=9.5)
        ax.set_xlim(0, max(vals) * 1.2)
        style(ax)
    axes[0].set_yticks(list(y), groups)
    fig.suptitle('Behaviour profiles per group (#5)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, 'behaviour_profile.png')


# -- 4. BC + RL vs scratch per worker (#6 Q2 table) ----------------------------

def bc_vs_scratch():
    rows = [  # worker, scratch, bc+rl, scripted
        ('defeat_zombie', 20, 45, 103),
        ('defeat_skeleton', 5, 13, 118),
        ('collect_iron', 25, 31, 116),
        ('collect_coal', 80, 88, 118),
        ('wake_up', 99, 97, 101),
        ('eat_cow', 102, 113, 120),
        ('collect_drink', 113, 112, 119),
        ('collect_stone', 114, 117, 120),
        ('5 crafting workers (each)', 120, 120, 120),
        ('wood, sapling, 3 place (each)', 120, 120, 120),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    y = range(len(rows))[::-1]
    for yy, (label, sc, bc, scripted) in zip(y, rows):
        ax.plot([sc, bc], [yy, yy], color=AXIS, linewidth=1.6, zorder=1)
        ax.plot([scripted], [yy], marker='|', markersize=11, color=INK2, zorder=2)
        ax.plot([sc], [yy], 'o', markersize=7, color=BASE, zorder=3,
                markeredgecolor='white', markeredgewidth=1.2)
        ax.plot([bc], [yy], 'o', markersize=7, color=HUMAN, zorder=3,
                markeredgecolor='white', markeredgewidth=1.2)
        if bc != sc:
            ax.text((sc + bc) / 2, yy + 0.3, f'{sc}→{bc}', ha='center',
                    color=INK2, fontsize=7.5)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(0, 128)
    ax.set_xlabel('successes out of 120 evaluation episodes (300k PPO steps per worker)')
    ax.set_title('Per worker: PPO from scratch vs behaviour-cloned first (#6)', loc='left', fontsize=11)
    style(ax)
    legend(ax, [('from scratch', BASE), ('BC + RL (human-seeded)', HUMAN), ('scripted worker', INK2)],
           loc='lower left')
    save(fig, 'bc_vs_scratch_workers.png')


# -- 5. #12: fixture-trained vs manager-start-trained --------------------------

def mstart_gain():
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.1))
    left = [  # label, old, new, color
        ('BC + RL workers', 7, 10, HUMAN),
        ('scratch workers', 6, 8, BASE),
    ]
    right = [
        ('reach wood pickaxe', 54, 84, HUMAN),
        ('reach stone pickaxe', 9, 32, HUMAN),
    ]
    for ax, rows, xmax, unit, title in (
            (axes[0], left, 17, '', 'achievements per life'),
            (axes[1], right, 100, '%', 'share of lives (BC + RL arm)')):
        y = range(len(rows))[::-1]
        for yy, (label, old, new, color) in zip(y, rows):
            ax.annotate('', xy=(new, yy), xytext=(old, yy),
                        arrowprops=dict(arrowstyle='-|>', color=color, linewidth=1.8))
            ax.plot([old], [yy], 'o', markersize=7, color=color, markerfacecolor='white',
                    markeredgewidth=1.6)
            ax.text(old, yy + 0.28, f'{old}{unit}', ha='center', color=INK2, fontsize=8)
            ax.text(new, yy + 0.28, f'{new}{unit}', ha='center', color=INK, fontsize=8)
        ax.set_yticks(list(y), [r[0] for r in rows])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(rows) - 0.25)
        ax.set_title(title, loc='left', fontsize=9.5)
        style(ax)
    fig.suptitle('Workers retrained from manager-visited start states (#12)',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, 'mstart_gain.png')


# -- 5b. #12 fix 2: the map summary (chapter 4) --------------------------------
# learning/bc_workers/near.md (level 2) and the per-start split by table distance
# (README, section "Map memory as a summary").

def near_gain():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.5), gridspec_kw=dict(width_ratios=(1, 1.15)))
    ax = axes[0]
    stages = ['fixture', 'manager\nstarts', '+ map\nsummary']
    for vals, color, dy in (((7, 10, 12), HUMAN, 0.9), ((6, 8, 8), BASE, -2.0)):
        ax.plot(range(3), vals, '-o', color=color, linewidth=1.8, markersize=6)
        for x, v in enumerate(vals):
            ax.text(x, v + dy, f'{v}', ha='center', color=INK, fontsize=8)
    ax.set_xticks(range(3), stages)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(0, 16)
    ax.set_title('achievements per life (median)', loc='left', fontsize=9.5)
    style(ax, xgrid=False)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    legend(ax, [('BC + RL workers', HUMAN), ('scratch workers', BASE)], loc='upper left')
    ax = axes[1]
    bands = [('adjacent', 35, 33, 35), ('2-9', 40, 20, 37), ('10+ (out of view)', 45, 5, 41)]
    y = range(len(bands))[::-1]
    for yy, (label, n, old, new) in zip(y, bands):
        ax.barh(yy + 0.18, 100 * old / n, height=0.34, color=AXIS)
        ax.barh(yy - 0.18, 100 * new / n, height=0.34, color=OAK)
        ax.text(100 * old / n + 1.5, yy + 0.18, f'{old}/{n}', va='center', color=INK2, fontsize=7.5)
        ax.text(100 * new / n + 1.5, yy - 0.18, f'{new}/{n}', va='center', color=INK, fontsize=7.5)
    ax.set_yticks(list(y), [b[0] for b in bands])
    ax.set_xlim(0, 112)
    ax.set_ylabel('table distance (cells)')
    ax.set_title('stone pickaxe worker success, by table distance', loc='left', fontsize=9.5)
    style(ax)
    handles = [plt.Line2D([], [], marker='s', linestyle='', markersize=7, color=c, label=l)
               for l, c in (('no map memory', AXIS), ('map summary', OAK))]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=8,
              labelcolor=INK2, handletextpad=0.3)
    fig.suptitle('#12: start states, then a compact map memory', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, 'near_gain.png')


# -- 6. Humanness vs score (chapters 3, 5, 6) ----------------------------------
# x: total variation of the first-3-unlock distribution to adults; y: ach/life.

def humanness_vs_score():
    pts = [  # label, TV to adults, ach/life, class, label offset
        ('adults (split half)', 0.32, 5, HUMAN, (-8, 5)),
        ('children', 0.33, 4, HUMAN, (-8, -13)),
        ('DQN extrinsic', 0.96, 7, BASE, (6, -13)),
        ('scripted OaK', 0.82, 16, OAK, (6, 4)),
        ('scripted + adult-prior order', 0.42, 13.4, OAK, (6, 4)),
        ('learned manager, scratch', 0.95, 15, OAK, (6, 6)),
        ('learned manager, from clone', 0.93, 15, OAK, (6, -14)),
        ('from clone + KL', 0.63, 14, OAK, (6, 4)),
        ('manager clone, no RL', 0.34, 7, OAK, (-8, 5)),
        ('entropy reward', 0.56, 7, OAK, (6, -13)),
        ('empowerment reward', 0.60, 9, OAK, (6, 4)),
        ('info-gain reward', 0.78, 7, OAK, (6, 6)),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for label, tv, ach, color, (dx, dy) in pts:
        ax.plot([tv], [ach], 'o', markersize=8, color=color,
                markeredgecolor='white', markeredgewidth=1.5, zorder=3)
        ax.annotate(label, (tv, ach), textcoords='offset points', xytext=(dx, dy),
                    fontsize=8, color=INK, ha='left' if dx > 0 else 'right')
    ax.set_xlim(1.02, 0.25)   # reversed: right = more human
    ax.set_ylim(0, 17.5)
    ax.set_xlabel('opening distance to adults (TV of first 3 unlocks) — more human-like →')
    ax.set_ylabel('achievements per life')
    ax.set_title('Achievements per life vs opening distance to adults', loc='left', fontsize=11)
    ax.grid(axis='both', color=GRID, linewidth=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    legend(ax, [('ours (OaK)', OAK), ('paper baselines', BASE), ('humans', HUMAN)], loc='lower left')
    save(fig, 'humanness_vs_score.png')


# -- 7. Idle transfer (#9 experiment 1) ----------------------------------------

def idle_transfer():
    rows = [  # label, adult-data value, child-data value, color
        ('humans', 38.4, 43.8, HUMAN),
        ('agents, manager + workers cloned', 37.2, 42.6, OAK),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    y = range(len(rows))[::-1]
    for yy, (label, a, c, color) in zip(y, rows):
        ax.annotate('', xy=(c, yy), xytext=(a, yy),
                    arrowprops=dict(arrowstyle='-|>', color=color, linewidth=1.8))
        ax.plot([a], [yy], 'o', markersize=7, color=color, markerfacecolor='white',
                markeredgewidth=1.6)
        ax.text(a, yy + 0.22, f'adults {a}%', ha='center', color=INK2, fontsize=8)
        ax.text(c, yy + 0.22, f'children {c}%', ha='center', color=INK, fontsize=8)
    ax.set_yticks(list(y), [r[0] for r in rows])
    ax.set_xlim(33, 48)
    ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel('share of steps idle (noop)')
    ax.set_title('Idle share by data group: humans and cloned agents (#9)', loc='left', fontsize=11)
    style(ax)
    save(fig, 'idle_transfer.png')


# -- 8. Architecture diagram (chapter 1, front page) ---------------------------

def oak_architecture():
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(8.4, 6.4))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 76)
    ax.axis('off')

    def box(x, y, w, h, edge, fill='white'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2',
                                    linewidth=1.6, edgecolor=edge, facecolor=fill))

    def text(x, y, t, size=8.5, color=INK, ha='center', weight='normal'):
        ax.text(x, y, t, fontsize=size, color=color, ha=ha, va='center', fontweight=weight)

    def arrow(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='-|>', color=INK2, linewidth=1.3))

    # manager
    box(4, 61, 92, 14, OAK)
    text(50, 72, 'MANAGER: decides what to do next', 11, weight='bold')
    text(50, 68, 'picks one of the 16 options, and may interrupt it (hungry, thirsty, zombie)')
    text(50, 63.8, 'versions: hand-written tech-tree rules  |  trained by RL (PPO)  |  cloned from adults',
         8, INK2)

    arrow(34, 61, 34, 52)
    text(32.5, 56.5, 'starts one option', ha='right')
    arrow(66, 52, 66, 61)
    text(67.5, 56.5, 'option ended: success or failure', ha='left')

    # workers
    box(4, 33, 92, 19, OAK)
    text(50, 49, 'WORKER: decides which button to press', 11, weight='bold')
    names = ['collect_wood', 'place_table', 'make_wood_pickaxe', 'eat_cow', '... 16 in all']
    x = 7
    for n, w in zip(names, (16, 15, 23, 13, 15)):
        box(x, 41.8, w, 4.4, AXIS)
        text(x + w / 2, 44, n, 8)
        x += w + 1.2
    text(50, 39, 'one option per achievement = a policy (what to press) + a termination rule (when to stop)')
    text(50, 35.6, 'versions: hand-written  |  cloned from humans, then PPO  |  PPO from scratch', 8, INK2)

    arrow(34, 33, 34, 24)
    text(32.5, 28.5, 'one button press per step', ha='right')
    arrow(66, 24, 66, 33)
    text(67.5, 28.5, 'what is on screen', ha='left')

    # environment
    box(4, 15, 92, 9, AXIS, '#f6f6f6')
    text(50, 21.3, 'CRAFTER', 11, weight='bold')
    text(50, 17.6, '9×7 view of the map, inventory, achievement counters '
                   '(a counter rising = that option succeeded)', 8)

    # one life
    text(4, 10.6, 'Example: part of one life. Each block is one option, lasting many button presses.',
         8.5, INK, 'left')
    blocks = [('collect_wood', 19), ('place_table', 15), ('make_wood_pickaxe', 22),
              ('collect_drink\n(thirsty)', 17), ('collect_stone', 17)]
    x = 4
    for i, (n, w) in enumerate(blocks):
        box(x, 2.5, w, 5.6, OAK, '#e3f7f2')
        text(x + w / 2, 5.3, n, 7.5)
        x += w + 0.5
    arrow(4, 0.6, 96, 0.6)
    text(97, 0.6, 'time', 8, INK2, 'left')
    save(fig, 'oak_architecture.png')


# -- 9. TL;DR: what a "lead" is, and every lead with its interval ---------------
# learning/significance.md (mean achievements, 95% bootstrap intervals).

def lead_explained():
    fig, ax = plt.subplots(figsize=(7.6, 2.9))
    rows = [('our agent\n(both levels learned,\nno human data)', 9.6, OAK),
            ('DQN', 6.7, BASE),
            ('adults', 5.8, HUMAN)]
    for y, (label, v, c) in zip((2, 1, 0), rows):
        ax.barh(y, v, height=0.55, color=c)
        ax.text(v - 0.15, y, f'{v}', va='center', ha='right', color=INK, fontsize=9, fontweight='bold')
    ax.plot([9.6, 9.6], [-0.35, 1.72], color=INK2, linewidth=0.9, linestyle=(0, (3, 3)))
    for y, other in ((1, 6.7), (0, 5.8)):
        ax.annotate('', xy=(9.6, y), xytext=(other, y),
                    arrowprops=dict(arrowstyle='<->', color=INK, linewidth=1.2, shrinkA=0, shrinkB=0))
        ax.text(9.9, y, f'lead = 9.6 − {other} = {9.6 - other:.1f}', va='center', fontsize=9)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.set_xlim(0, 15.5)
    ax.set_ylim(-0.5, 2.45)
    ax.set_xlabel('average achievements per life')
    ax.set_title('A "lead" is one average minus another', loc='left', fontsize=11)
    style(ax)
    save(fig, 'lead_explained.png')


def leads():
    agents = ['BOTH LEARNED,\nhuman data', 'BOTH LEARNED,\nno human data', 'learned workers,\nhuman data', 'learned workers,\nfrom scratch',
              'learned manager', 'nothing learned\n(reference)']
    data = {  # comparator: (per life, per session) as (lead, low, high) per agent
        'DQN': ([(2.6, 1.1, 3.9), (2.9, 1.9, 3.9), (4.0, 2.8, 5.2), (1.5, 0.2, 2.8), (7.0, 5.9, 8.1), (8.3, 7.4, 9.2)],
                [(3.1, 2.2, 4.0), (3.2, 1.9, 4.3), (4.0, 3.2, 4.8), (3.2, 1.8, 4.4), (5.1, 4.6, 5.7), (5.2, 4.8, 5.8)]),
        'adults': ([(3.5, 2.0, 4.9), (3.8, 2.7, 4.8), (4.9, 3.7, 6.1), (2.4, 1.0, 3.7), (7.9, 6.8, 9.0), (9.2, 8.2, 10.2)],
                   [(1.7, 0.7, 2.9), (1.9, 0.4, 3.2), (2.6, 1.6, 3.7), (1.9, 0.3, 3.3), (3.8, 2.9, 4.7), (3.9, 3.1, 4.8)]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 5.4), sharex=True, sharey=True)
    y = [5, 4, 3, 2, 1, 0]
    for ax, (name, (life, sess)) in zip(axes, data.items()):
        for series, dy, fill in ((life, 0.17, OAK), (sess, -0.17, 'white')):
            for yy, (d, lo, hi) in zip(y, series):
                ax.plot([lo, hi], [yy + dy] * 2, color=OAK, linewidth=2)
                ax.plot([d], [yy + dy], 'o', markersize=6.5, color=OAK, markerfacecolor=fill,
                        markeredgewidth=1.5)
                ax.text(hi + 0.2, yy + dy, f'+{d}', va='center', fontsize=7.5)
        ax.axvline(0, color=INK, linewidth=1.2)
        ax.set_title(f'lead over {name}', loc='left', fontsize=9.5)
        style(ax)
    axes[0].set_yticks(y, agents)
    axes[0].set_xlim(-2.5, 11.8)
    axes[0].set_ylim(-0.6, 5.6)
    fig.supxlabel('← they are ahead      0 = no difference      our agent is ahead →   (achievements)',
                  fontsize=8.5, color=INK2)
    handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=7, color=OAK,
                          markerfacecolor=f, markeredgewidth=1.5, label=l)
               for l, f in (('per life', OAK), ('per session (equal steps)', 'white'))]
    fig.legend(handles=handles, loc='upper right', ncol=2, frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle('How far ahead, with 95% intervals', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'leads.png')


def planning():
    """#17: planning manager at 100k steps against PPO, per worker set."""
    rows = ['planning\n100k steps', 'planning off\n100k steps', 'PPO\n100k steps', 'PPO\n1M steps']
    data = {  # mean, per-seed means
        'over learned workers (no human data)': [(6.5, (6.2, 6.5, 7.0)), (5.0, (5.2, 4.4, 5.3)),
                                                 (6.6, (6.7, 6.9, 6.4)), (9.6, (9.9, 9.3, 9.4))],
        'over hand-written workers': [(6.7, (6.9, 7.0, 6.1)), (6.5, (5.5, 7.6, 6.4)),
                                      (10.2, (10.1, 10.8, 9.9)), (13.7, (14.2, 13.8, 13.2))],
    }
    grey = '#a8adb3'
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True, sharey=True)
    y = [3, 2, 1, 0]
    for ax, (name, vals) in zip(axes, data.items()):
        for yy, (m, seeds), c in zip(y, vals, (OAK, grey, grey, grey)):
            ax.barh(yy, m, height=0.5, color=c)
            ax.plot(seeds, [yy] * 3, 'o', markersize=4.5, color=INK, markerfacecolor='white', markeredgewidth=1)
            ax.text(max(m, *seeds) + 0.3, yy, f'{m}', va='center', fontsize=8.5)
        ax.set_title(name, loc='left', fontsize=9.5)
        style(ax)
    axes[0].set_yticks(y, rows)
    axes[0].set_xlim(0, 16)
    fig.supxlabel('mean achievements per life (dots: the three training seeds)', fontsize=8.5, color=INK2)
    fig.suptitle('Planning with option models did not learn faster than PPO', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'planning.png')


def imagined():
    """#18: PPO manager with imagined lives at 100k steps."""
    rows = ['PPO + imagined lives\n100k steps', 'PPO + extra real updates\n100k steps', 'PPO alone\n100k steps',
            'PPO alone\n1M steps']
    data = {
        'over learned workers (no human data)': [(8.9, (8.5, 9.5, 8.7)), (7.9, (8.1, 7.6, 8.0)),
                                                 (6.4, (6.0, 7.0, 6.3)), (9.6, (9.9, 9.3, 9.4))],
        'over hand-written workers': [(12.5, (13.2, 11.6, 12.9)), (11.0, (10.8, 11.3, 10.8)),
                                      (9.7, (9.3, 10.1, 9.7)), (13.7, (14.2, 13.8, 13.2))],
    }
    grey = '#a8adb3'
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharex=True, sharey=True)
    y = [3, 2, 1, 0]
    for ax, (name, vals) in zip(axes, data.items()):
        for yy, (m, seeds), c in zip(y, vals, (OAK, grey, grey, grey)):
            ax.barh(yy, m, height=0.5, color=c)
            ax.plot(seeds, [yy] * 3, 'o', markersize=4.5, color=INK, markerfacecolor='white', markeredgewidth=1)
            ax.text(max(m, *seeds) + 0.3, yy, f'{m}', va='center', fontsize=8.5)
        ax.set_title(name, loc='left', fontsize=9.5)
        style(ax)
    axes[0].set_yticks(y, rows)
    axes[0].set_xlim(0, 16)
    fig.supxlabel('mean achievements per life (dots: the three training seeds)', fontsize=8.5, color=INK2)
    fig.suptitle('Imagined lives: most of the 1M-step score from a tenth of the steps', x=0.01, ha='left',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'imagined.png')


def discovery():
    """#20: generated skills against the hand-picked 16."""
    grey = '#a8adb3'
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 4.4), gridspec_kw=dict(width_ratios=[1, 1.15]))
    rows = [('generated skills\nround 1 (1.2M steps)', 4.6, (4.4, 4.5, 4.9), OAK),
            ('round 2 (2.4M)', 4.4, (4.3, 4.5, 4.4), OAK), ('round 3 (3.7M)', 5.0, (5.8, 4.9, 4.2), OAK),
            ('round 4 (4.9M)', 5.2, (5.5, 5.2, 5.0), OAK),
            ('hand-picked skills\n(4.9M)', 8.9, (8.5, 9.5, 8.7), grey), ('random agent', 2.5, (), grey)]
    for yy, (name, m, seeds, c) in zip(range(len(rows) - 1, -1, -1), rows):
        ax.barh(yy, m, height=0.55, color=c)
        if seeds:
            ax.plot(seeds, [yy] * 3, 'o', markersize=4.5, color=INK, markerfacecolor='white', markeredgewidth=1)
        ax.text(max((m, *seeds)) + 0.25, yy, f'{m}', va='center', fontsize=8.5)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [r[0] for r in rows])
    ax.set_xlim(0, 11)
    ax.set_xlabel('mean achievements per life', fontsize=8.5, color=INK2)
    ax.set_title('score', loc='left', fontsize=9.5)
    style(ax)
    ach = [('collect sapling', 99, 93), ('place plant', 97, 86), ('collect wood', 91, 97), ('place table', 77, 87),
           ('wake up', 72, 83), ('collect drink', 30, 86), ('wood sword', 26, 82), ('wood pickaxe', 15, 78),
           ('eat cow', 10, 10), ('collect stone', 2, 71), ('place furnace', 0, 42), ('stone pickaxe', 0, 38),
           ('collect coal', 1, 33)]
    y = [len(ach) - 1 - i for i in range(len(ach))]
    bx.barh([v + 0.19 for v in y], [a[1] for a in ach], height=0.34, color=OAK, label='generated skills')
    bx.barh([v - 0.19 for v in y], [a[2] for a in ach], height=0.34, color=grey, label='hand-picked skills')
    bx.set_yticks(y, [a[0] for a in ach])
    bx.set_xlim(0, 100)
    bx.set_xlabel('% of lives in which it is reached', fontsize=8.5, color=INK2)
    bx.set_title('which achievements', loc='left', fontsize=9.5)
    style(bx)
    bx.legend(loc='lower right', frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle('Generated skills keep 59% of the score: the easy half of the game', x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, 'discovery.png')


def balanced():
    """#22: balanced worker start states teach the deep skills, the manager does not call them."""
    grey = '#a8adb3'
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    panels = [(ax, 'in worker training: % of attempts that succeed',
               [('more stone', 37, 3), ('face furnace', 13, 0), ('more coal', 7, 0), ('more stone pickaxe', 3, 0),
                ('more wood pickaxe', 21, 23)]),
              (bx, 'in evaluation: % of lives in which it is reached',
               [('collect stone', 6, 2), ('place furnace', 2, 0), ('collect coal', 2, 1), ('stone pickaxe', 1, 0),
                ('wood pickaxe', 20, 15)])]
    for a, title, rows in panels:
        y = [len(rows) - 1 - i for i in range(len(rows))]
        a.barh([v + 0.19 for v in y], [r[1] for r in rows], height=0.34, color=OAK, label='balanced start states (#22)')
        a.barh([v - 0.19 for v in y], [r[2] for r in rows], height=0.34, color=grey, label='start states as met (#20)')
        for v, r in zip(y, rows):
            a.text(r[1] + 1, v + 0.19, f'{r[1]}%', va='center', fontsize=8)
            a.text(r[2] + 1, v - 0.19, f'{r[2]}%', va='center', fontsize=8, color=INK2)
        a.set_yticks(y, [r[0] for r in rows])
        a.set_xlim(0, 50)
        a.set_title(title, loc='left', fontsize=9.5)
        style(a)
    bx.legend(loc='center right', frameon=False, fontsize=8, labelcolor=INK2)
    fig.suptitle('The skills learn to mine stone, but the manager never calls for it: score 5.0 against 5.2',
                 x=0.01, ha='left', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, 'balanced.png')


if __name__ == '__main__':
    balanced()
    discovery()
    imagined()
    planning()
    lead_explained()
    leads()
    oak_architecture()
    q1_achievements()
    exploration_metrics()
    behaviour_profile()
    bc_vs_scratch()
    mstart_gain()
    near_gain()
    humanness_vs_score()
    idle_transfer()
