"""
CSC 580 HW#3 "QLearning.py" -- Q-learning for the Snake Game (Part 1)

Run from the command line, in the folder with SnakeEnv.py and Agent.py:

    python QLearning.py train                       # train; save the best Q-table to qtable.csv
    python QLearning.py eval                        # evaluate the saved Q-table (greedy, no display)
    python QLearning.py eval --display              # watch it play (1 run, slow: 0.2 s per step)
    python QLearning.py random                      # baseline: random actions

Options:  --runs N   --steps N   --qtable FILE   --seed N
          --epsilon E   --decay D   (training only: starting epsilon, decay rate per step)
          --closer R    --farther R (reward for a step that does / does not get closer to the
                                     apple; default +1 / -1, see SnakeEnv.py. In eval and random
                                     they only change how Reward is computed: give eval the same
                                     values as train, so that its Reward uses the same rewards)

You do not need to change this file (if you do, submit it and say why in the write-up).
"""
import argparse
import copy
import random

import numpy as np

import SnakeEnv as snake_env
import Agent as agent_class

# Default parameters (Part 1)
PARAMS = {
    'gamma': 0.95,
    'alpha': 0.7,
    'epsilon': 0.6,          # exploration probability at start
    'epsilon_min': 0.01,     # minimum epsilon
    'epsilon_decay': 0.995,  # epsilon is multiplied by this after every step
}


def set_seed(seed):
    """ Seed both random number generators an Agent may use. """
    random.seed(seed)
    np.random.seed(seed)


def q_learning(agent, env, max_steps, train=True, seed=None, policy=None):
    """
    Play 'max_steps' steps of the (continuing) game. If 'train', the agent chooses
    epsilon-greedy actions and updates its Q-table; otherwise it plays greedily and
    nothing is learned. policy='random' plays random actions instead (a baseline).
    Returns a dict of statistics for this run:
        reward   -- sum of the rewards received (undiscounted)
        apples   -- number of apples eaten
        deaths   -- number of times the snake hit a wall or itself
        closer   -- number of steps that moved the snake closer to the apple
        farther  -- number of steps that did not
        visited  -- number of distinct states visited in THIS run
        qtable   -- number of states in the agent's Q-table (agent.num_states_visited())
    """
    state, info = env.reset(seed=seed)
    agent.init_state(state) #(A)

    stats = {'reward': 0.0, 'apples': 0, 'deaths': 0, 'closer': 0, 'farther': 0}
    visited = set()

    for i in range(max_steps):
        visited.add(agent_class.Agent.state_to_int(state))

        # Select the action to take at this state.
        if policy == 'random':
            action = random.randrange(env.action_space)
        elif train:
            action = agent.select_action(state)  #(A) epsilon greedy selection
        else:
            action = agent.select_greedy(state)  #(A) greedy selection

        # Environment executes the selected action.
        next_state, reward, terminated, truncated, info = env.step(action)

        # Q-learning if training -- update the Q-table.
        # (After a death the game continues from next_state, so there is no terminal state.)
        if train:
            agent.update_Qtable(state, action, reward, next_state)  #(A)

        state = next_state

        stats['reward'] += reward
        event = info['event']          # 'apple', 'death', 'closer' or 'farther'
        if event == 'apple':
            stats['apples'] += 1
        elif event == 'death':
            stats['deaths'] += 1
        else:
            stats[event] += 1

    stats['visited'] = len(visited)
    stats['qtable'] = agent.num_states_visited() #(A)
    return stats


def format_stats(s):
    return ("Reward={:>8.1f}, #Apples={:>5.1f}, #Deaths={:>5.1f}, #Closer={:>6.1f}, #Farther={:>6.1f}, "
            "#StatesVisited={:>5.1f}, #QTableStates={:>5.1f}".format(
                s['reward'], s['apples'], s['deaths'], s['closer'], s['farther'], s['visited'], s['qtable']))


def mean_stats(results):
    return {k: float(np.mean([r[k] for r in results])) for k in results[0]}


def run_ql(num_runs, num_steps, params, qtable_file=None, display=False, train=False,
           rewards=None, seed=0, policy=None, verbose=True):
    """
    Do q_learning() 'num_runs' times, each with a new environment and a new agent, and
    'num_steps' steps per run. Run k uses seed (seed + k).
      train=True : each run learns from an empty Q-table; the Q-table of the run with the
                   most apples (fewest deaths on a tie) is written to 'qtable_file'.
      train=False: each run reads 'qtable_file' (unless policy='random') and plays greedily.
    'rewards' (a dict) overrides the environment's default rewards (see SnakeEnv.py).
    Returns the list of per-run statistics (dicts; see q_learning()).
    """
    results_list = []
    best_key, best_agent = None, None

    for run in range(num_runs):
        set_seed(seed + run)
        env = snake_env.SnakeEnv(rewards=rewards)
        env.display = display
        agent = agent_class.Agent(env, copy.deepcopy(params))

        if not train and qtable_file is not None and policy is None:
            agent.read_qtable(qtable_file) #(A)

        stats = q_learning(agent, env, num_steps, train=train, seed=seed + run, policy=policy)
        results_list.append(stats)
        env.close()
        if verbose:
            print("* Run {}: {}".format(run, format_stats(stats)))

        key = (stats['apples'], -stats['deaths'])
        if best_key is None or key > best_key:
            best_key, best_agent = key, agent

    if train and qtable_file is not None:
        best_agent.write_qtable(qtable_file) #(A)
        if verbose:
            print("Q-table of the best run ({} apples) written to {}".format(best_key[0], qtable_file))

    if verbose:
        print("\n** Mean: {}".format(format_stats(mean_stats(results_list))))
    return results_list


def train_and_evaluate(num_runs, train_steps, eval_steps, params, rewards=None, seed=0):
    """
    For Part 2. For each of 'num_runs' runs: train a new agent for 'train_steps' steps,
    then evaluate the learned Q-table greedily (no learning) for 'eval_steps' steps.
    Run k uses seed (seed + k) for training and (seed + k + 1000) for evaluation, the same
    seeds as 'python QLearning.py train --runs 1 --seed k' and 'eval --seed k'.
    Returns two lists of per-run statistics: (training, evaluation).
    """
    train_list, eval_list = [], []
    for run in range(num_runs):
        set_seed(seed + run)
        env = snake_env.SnakeEnv(rewards=rewards)
        agent = agent_class.Agent(env, copy.deepcopy(params))
        train_list.append(q_learning(agent, env, train_steps, train=True, seed=seed + run))

        set_seed(seed + run + 1000)
        eval_list.append(q_learning(agent, env, eval_steps, train=False, seed=seed + run + 1000))
        env.close()
    return train_list, eval_list


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Q-learning for the Snake Game (Part 1)")
    ap.add_argument("mode", choices=["train", "eval", "random"])
    ap.add_argument("--runs", type=int, default=None, help="default: 10 (1 with --display)")
    ap.add_argument("--steps", type=int, default=None, help="default: 3000 for train, 1000 otherwise")
    ap.add_argument("--qtable", default="qtable.csv")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epsilon", type=float, default=PARAMS['epsilon'])
    ap.add_argument("--decay", type=float, default=PARAMS['epsilon_decay'])
    ap.add_argument("--closer", type=float, default=None, help="reward for a step closer to the apple")
    ap.add_argument("--farther", type=float, default=None, help="reward for a step not closer")
    ap.add_argument("--display", action="store_true", help="show the game (slow)")
    args = ap.parse_args()

    params = dict(PARAMS, epsilon=args.epsilon, epsilon_decay=args.decay)
    runs = args.runs if args.runs is not None else (1 if args.display else 10)
    steps = args.steps if args.steps is not None else (3000 if args.mode == "train" else 1000)

    rewards = {}
    if args.closer is not None:
        rewards['closer'] = args.closer
    if args.farther is not None:
        rewards['farther'] = args.farther

    if args.mode == "train":
        run_ql(runs, steps, params, args.qtable, display=args.display, train=True, seed=args.seed,
               rewards=rewards or None)
    elif args.mode == "eval":
        run_ql(runs, steps, params, args.qtable, display=args.display, train=False, seed=args.seed + 1000,
               rewards=rewards or None)
    else:
        run_ql(runs, steps, params, None, display=args.display, train=False, seed=args.seed + 1000,
               policy="random")
