"""
CSC 580 HW#2 "cliff_utils.py" -- environment, training/evaluation loops and plotting
for the Cliff Walking assignment.

This file is COMPLETE.  You do not need to change it (but read it: it defines exactly
how training and evaluation are done).
"""
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from cliff_agents import N_ROWS, N_COLS, N_STATES, START, GOAL, CLIFF

ARROWS = {0: (0, 0.35), 1: (0.35, 0), 2: (0, -0.35), 3: (-0.35, 0)}   # up, right, down, left (dx, dy)


# -----------------------------------------------------------------------------
# Environment
# -----------------------------------------------------------------------------
def make_env(slippery=False):
    """CliffWalking-v1 from Gymnasium.  Every step costs -1; stepping into the cliff costs -100
    and sends the agent back to START (the episode does NOT end).  Reaching GOAL ends the episode.
    With slippery=True the agent moves in the intended direction with probability 1/3 and
    in each of the two perpendicular directions with probability 1/3."""
    return gym.make("CliffWalking-v1", is_slippery=slippery)


def get_model(env):
    """The transition model P[s][a] = [(prob, next_state, reward, terminated), ...]."""
    return env.unwrapped.P


# -----------------------------------------------------------------------------
# Training and evaluation
# -----------------------------------------------------------------------------
def run_episode(env, agent, train=True, max_steps=10_000):
    """
    Play one episode.
      train=True : actions are epsilon-greedy (agent.select_action); agent.update() is called after every
                   step and agent.end_episode() at the end (Monte Carlo learns only there).
      train=False: actions are greedy (agent.greedy_action) and Q is NOT changed (evaluation).
    Returns (sum of rewards, number of steps, reached_goal).
    """
    choose = agent.select_action if train else agent.greedy_action
    s, _ = env.reset(seed=int(agent.rng.integers(2**31)))
    a = choose(s)
    total, steps, reached = 0.0, 0, False
    for steps in range(1, max_steps + 1):
        s_next, r, terminated, truncated, _ = env.step(a)
        total += r
        if train and agent.needs_next_action:        # SARSA: pick A' first, then update with it
            a_next = choose(s_next)
            agent.update(s, a, r, s_next, a_next, terminated)
        else:                                         # Q-learning, Monte Carlo (and evaluation)
            if train:
                agent.update(s, a, r, s_next, None, terminated)
            a_next = choose(s_next)
        s, a = s_next, a_next
        if terminated or truncated:
            reached = terminated
            break
    if train:
        agent.end_episode()
    return total, steps, reached


def evaluate_greedy(agent, env, n_episodes=1, max_steps=100):
    """Mean sum of rewards of the GREEDY policy (no exploration, no learning).
    One episode is enough in the deterministic environment.  With slippery=True use more episodes
    and a longer cut-off, e.g. n_episodes=100, max_steps=1000 (the optimal path then takes about 65 steps).
    An episode that has not reached the goal after max_steps is cut off (its return is then very low)."""
    results = [run_episode(env, agent, train=False, max_steps=max_steps) for _ in range(n_episodes)]
    return float(np.mean([r[0] for r in results])), float(np.mean([r[2] for r in results]))


def value_error(Q, V_star):
    """Largest error  |max_a Q(s,a) - V*(s)|  over the states the agent can actually be in
    (not the cliff, not the goal)."""
    states = [s for s in range(N_STATES) if s not in CLIFF and s != GOAL]
    return float(np.max(np.abs(Q[states].max(axis=1) - V_star[states])))


def train(agent_class, n_episodes=500, seed=0, slippery=False, V_star=None, **agent_kwargs):
    """
    Train one agent for n_episodes.  Returns a dict with
      'returns' : sum of rewards of every TRAINING episode (the epsilon-greedy behavior),
      'errors'  : value_error(Q, V_star) after every episode (only if V_star is given),
      'agent'   : the trained agent.
    """
    env = make_env(slippery)
    agent = agent_class(seed=seed, **agent_kwargs)
    returns, errors = [], []
    for ep in range(n_episodes):
        total, _, _ = run_episode(env, agent, train=True)
        returns.append(total)
        if V_star is not None:
            errors.append(value_error(agent.Q, V_star))
    env.close()
    return {"returns": np.array(returns), "errors": np.array(errors), "agent": agent}


def train_many(agent_class, n_seeds=20, **kwargs):
    """train() with seeds 0..n_seeds-1.  Returns the list of result dicts."""
    return [train(agent_class, seed=s, **kwargs) for s in range(n_seeds)]


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def smooth(x, k=10):
    """Moving average over the last k values (same length as x)."""
    x = np.asarray(x, dtype=float)
    c = np.cumsum(np.insert(x, 0, 0.0))
    return np.array([(c[i + 1] - c[max(0, i + 1 - k)]) / min(k, i + 1) for i in range(len(x))])


def _draw_grid(ax, title=""):
    for s in range(N_STATES):
        row, col = divmod(s, N_COLS)
        color = "#555555" if s in CLIFF else "white"
        ax.add_patch(Rectangle((col, N_ROWS - 1 - row), 1, 1, facecolor=color, edgecolor="#bbbbbb"))
    for s, label in [(START, "S"), (GOAL, "G")]:
        row, col = divmod(s, N_COLS)
        ax.text(col + 0.5, N_ROWS - 1 - row + 0.5, label, ha="center", va="center", fontsize=14, weight="bold")
    ax.text(6, 0.5, "The Cliff", ha="center", va="center", color="white", fontsize=12)
    ax.set_xlim(0, N_COLS); ax.set_ylim(0, N_ROWS); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title)


def plot_values(V, title="State values", ax=None):
    """Heat map of 48 numbers on the grid (e.g. state values V, or errors), with the number in each cell."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.4))
    _draw_grid(ax, title)
    vmin = min(V[s] for s in range(N_STATES) if s not in CLIFF)
    vmax = max(V[s] for s in range(N_STATES) if s not in CLIFF)
    for s in range(N_STATES):
        if s in CLIFF:
            continue
        row, col = divmod(s, N_COLS)
        shade = plt.cm.viridis((V[s] - vmin) / (vmax - vmin + 1e-9))
        ax.add_patch(Rectangle((col, N_ROWS - 1 - row), 1, 1, facecolor=shade, alpha=.55, edgecolor="#bbbbbb"))
        ax.text(col + 0.5, N_ROWS - 1 - row + 0.2, "%.0f" % V[s], ha="center", fontsize=8)
    return ax


def greedy_path(Q, max_steps=60):
    """States visited by the deterministic greedy policy argmax_a Q(s,a) from START
    (in the deterministic environment).  Stops at the goal, at the cliff, or after max_steps.
    It always follows the intended moves, so it does not show a slippery policy: use plot_policy() then."""
    env = make_env(False).unwrapped
    s, path = START, [START]
    for _ in range(max_steps):
        a = int(np.argmax(Q[s]))
        _, s_next, r, terminated = env.P[s][a][0]
        if r == -100:                    # walked into the cliff
            row, col = divmod(s, N_COLS)
            path.append(N_COLS * (row + 1) + col)
            break
        s = int(s_next); path.append(s)
        if terminated:
            break
    return path


def plot_paths(paths, title="Greedy paths", ax=None):
    """paths: dict {label: list of states}.  Draws each path on the grid with an offset."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.4))
    _draw_grid(ax, title)
    for k, (label, path) in enumerate(paths.items()):
        off = 0.15 * (k - (len(paths) - 1) / 2)
        xs = [divmod(s, N_COLS)[1] + 0.5 + off for s in path]
        ys = [N_ROWS - 1 - divmod(s, N_COLS)[0] + 0.5 + off for s in path]
        ax.plot(xs, ys, "-o", ms=3, lw=2.5, label="%s (%d steps)" % (label, len(path) - 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=len(paths), fontsize=9)
    return ax


def plot_policy(Q, title="Greedy policy", ax=None):
    """Arrow for argmax_a Q(s,a) in every non-cliff, non-goal state."""
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 3.4))
    _draw_grid(ax, title)
    for s in range(N_STATES):
        if s in CLIFF or s == GOAL:
            continue
        row, col = divmod(s, N_COLS)
        dx, dy = ARROWS[int(np.argmax(Q[s]))]
        ax.arrow(col + 0.5 - dx / 2, N_ROWS - 1 - row + 0.5 - dy / 2, dx, dy, head_width=0.15, color="k")
    return ax
