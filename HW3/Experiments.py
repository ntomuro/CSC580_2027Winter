"""
CSC 580 HW#3 "Experiments.py" -- Part 2 experiments: reward shaping and epsilon

Run from the command line, in the folder with SnakeEnv.py, Agent.py and QLearning.py:

    python Experiments.py shaping                       # 4 reward schemes, 10 runs x 3000 training steps
    python Experiments.py shaping --steps 10000 --schemes none closer_only
    python Experiments.py epsilon                       # constant epsilon 0, 0.1, 0.3, 0.5, 0.9

Every run trains a NEW agent (empty Q-table), then evaluates the learned Q-table greedily
(no learning) for 1000 steps. Results are printed as a table and saved to a csv file
(one row per run) and a chart (png).

Options:  --runs N   --steps N (training steps)   --eval-steps N   --seed N

You do not need to change this file.
"""
import argparse
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")            # write files; no window
import matplotlib.pyplot as plt

import QLearning as ql

# Rewards for a step without an apple or a death. Apples (+10) and deaths (-100) are unchanged.
SCHEMES = {
    'shaped':       {'closer': 1, 'farther': -1},   # the default
    'none':         {'closer': 0, 'farther': 0},    # no shaping: only apples and deaths
    'closer_only':  {'closer': 1, 'farther': 0},
    'farther_only': {'closer': 0, 'farther': -1},
}
EPSILONS = [0.0, 0.1, 0.3, 0.5, 0.9]

TRAIN_COLOR, EVAL_COLOR = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def per1000(values, steps):
    return np.array(values, dtype=float) * 1000.0 / steps


def run_conditions(conditions, runs, train_steps, eval_steps, seed):
    """ conditions: list of (label, params, rewards). Returns rows (dicts), one per run. """
    rows = []
    for label, params, rewards in conditions:
        tr, ev = ql.train_and_evaluate(runs, train_steps, eval_steps, params, rewards, seed)
        for k, (t, e) in enumerate(zip(tr, ev)):
            row = {'condition': label, 'run': k}
            row.update({'train_' + key: v for key, v in t.items()})
            row.update({'eval_' + key: v for key, v in e.items()})
            rows.append(row)
        print("  done: {}".format(label), flush=True)
    return rows


def summarize(rows, labels, train_steps, eval_steps):
    """ Mean and SD over runs, per condition, as rates per 1000 steps (and raw states). """
    out = {}
    for lab in labels:
        rr = [r for r in rows if r['condition'] == lab]
        s = {}
        for phase, steps in (('train', train_steps), ('eval', eval_steps)):
            for key in ('apples', 'deaths', 'farther'):
                v = per1000([r[phase + '_' + key] for r in rr], steps)
                s[phase + '_' + key] = (v.mean(), v.std())
        s['states'] = (np.mean([r['train_qtable'] for r in rr]), np.std([r['train_qtable'] for r in rr]))
        out[lab] = s
    return out


def print_table(summary, title):
    print("\n" + title)
    print("(per 1000 steps; mean +- SD over runs; 'eval farther' = greedy moves that did not get closer to the apple)")
    head = "{:<14} | {:>15} {:>15} | {:>15} {:>15} {:>15} | {:>7}".format(
        "condition", "train apples", "train deaths", "eval apples", "eval deaths", "eval farther", "states")
    print(head)
    print("-" * len(head))
    for lab, s in summary.items():
        cell = lambda k: "{:7.1f} +-{:5.1f}".format(*s[k])
        print("{:<14} | {:>15} {:>15} | {:>15} {:>15} {:>15} | {:>7.0f}".format(
            lab, cell('train_apples'), cell('train_deaths'), cell('eval_apples'),
            cell('eval_deaths'), cell('eval_farther'), s['states'][0]))


def save_csv(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("per-run results written to {}".format(path))


def style(ax, title, ylabel):
    ax.set_title(title, color=TEXT, fontsize=12, loc='left')
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT2)


def plot_bars(summary, path, suptitle):
    labels = list(summary)
    x = np.arange(len(labels))
    w = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in ((axes[0], 'apples', 'Apples per 1000 steps'),
                           (axes[1], 'deaths', 'Deaths per 1000 steps')):
        for off, phase, color, name in ((-w / 2 - 0.01, 'train', TRAIN_COLOR, 'training (epsilon-greedy)'),
                                        (w / 2 + 0.01, 'eval', EVAL_COLOR, 'evaluation (greedy)')):
            m = np.array([summary[l][phase + '_' + key][0] for l in labels])
            sd = np.array([summary[l][phase + '_' + key][1] for l in labels])
            ax.bar(x + off, m, w, color=color, label=name, yerr=sd,
                   error_kw=dict(ecolor="#888888", elinewidth=1, capsize=3))
            for xi, mi, si in zip(x + off, m, sd):
                ax.annotate("{:.1f}".format(mi), (xi, mi + si), textcoords="offset points", xytext=(0, 3),
                            ha='center', va='bottom', fontsize=8, color=TEXT)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        style(ax, title, "per 1000 steps")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(suptitle, color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=120)
    print("chart written to {}".format(path))


def plot_lines(summary, xs, path, suptitle):
    labels = list(summary)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key, title in ((axes[0], 'apples', 'Apples per 1000 steps'),
                           (axes[1], 'deaths', 'Deaths per 1000 steps')):
        for phase, color, name in (('train', TRAIN_COLOR, 'training (epsilon-greedy)'),
                                   ('eval', EVAL_COLOR, 'evaluation (greedy)')):
            m = np.array([summary[l][phase + '_' + key][0] for l in labels])
            sd = np.array([summary[l][phase + '_' + key][1] for l in labels])
            ax.fill_between(xs, m - sd, m + sd, color=color, alpha=0.12, linewidth=0)
            ax.plot(xs, m, color=color, linewidth=2, marker='o', markersize=7, label=name)
        ax.set_xticks(xs)
        ax.set_xlabel("epsilon (constant during training)", color=TEXT2)
        style(ax, title, "per 1000 steps")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.suptitle(suptitle, color=TEXT, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=120)
    print("chart written to {}".format(path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Part 2 experiments for the Snake Game")
    ap.add_argument("experiment", choices=["shaping", "epsilon"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--steps", type=int, default=3000, help="training steps per run")
    ap.add_argument("--eval-steps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--schemes", nargs="+", choices=list(SCHEMES), default=list(SCHEMES),
                    help="reward schemes to run (shaping only)")
    args = ap.parse_args()

    if args.experiment == "shaping":
        conds = [(name, ql.PARAMS, SCHEMES[name]) for name in args.schemes]
        title = "Reward shaping: {} runs x {} training steps, then {} greedy steps".format(
            args.runs, args.steps, args.eval_steps)
    else:
        conds = [("eps={}".format(e), dict(ql.PARAMS, epsilon=e, epsilon_decay=1.0), None) for e in EPSILONS]
        title = "Constant epsilon (shaped rewards): {} runs x {} training steps, then {} greedy steps".format(
            args.runs, args.steps, args.eval_steps)

    print(title)
    rows = run_conditions(conds, args.runs, args.steps, args.eval_steps, args.seed)
    summary = summarize(rows, [c[0] for c in conds], args.steps, args.eval_steps)
    print_table(summary, title)

    tag = "{}_{}".format(args.experiment, args.steps)
    save_csv(rows, "results_{}.csv".format(tag))
    if args.experiment == "shaping":
        plot_bars(summary, "{}.png".format(tag), title)
    else:
        plot_lines(summary, EPSILONS, "{}.png".format(tag), title)
