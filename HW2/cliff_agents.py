"""
CSC 580 HW#2 "cliff_agents.py" -- Value iteration, Monte Carlo control and two TD control agents
(SARSA, Q-learning) for the Cliff Walking problem.

Name:
Student ID:
Course: CSC 580
Assignment: HW#2

Fill in every place marked "(*) TODO". Do not change function names or signatures:
the notebook hw2_cliffwalking.ipynb and cliff_utils.py call them.
"""
import numpy as np

# The grid: 4 rows x 12 columns, states numbered row by row (state = 12 * row + col).
N_ROWS, N_COLS = 4, 12
N_STATES = N_ROWS * N_COLS          # 48
N_ACTIONS = 4                       # 0 = up, 1 = right, 2 = down, 3 = left (Gymnasium's order)
START, GOAL = 36, 47                # bottom-left and bottom-right corners
CLIFF = list(range(37, 47))         # the bottom row between them


# =============================================================================
# Part 1. Dynamic programming (value iteration)
# =============================================================================
def q_value(P, V, s, a, gamma):
    """
    One-step lookahead: the value of taking action a in state s and then following V,

        q(s, a) = sum over (p, s', r, terminated) in P[s][a] of  p * (r + gamma * V[s'] * (1 - terminated))

    P[s][a] is a list of (probability, next_state, reward, terminated) tuples, exactly as
    given by env.unwrapped.P.  A terminating transition contributes no future value.
    """
    ## (*) TODO (A1): return the one-step lookahead value (one line is enough).
    #
    #
    return 0.0  # for now


def value_iteration(P, gamma=1.0, theta=1e-8, max_sweeps=10_000):
    """
    Value iteration (Lecture 3, Dynamic Programming).

    Repeat sweeps over all states (skip the GOAL, whose value stays 0):
        V[s] <- max_a q_value(P, V, s, a, gamma)
    until the largest change of any V[s] in one sweep is smaller than theta.

    Returns
    -------
    V : np.ndarray, shape (48,)      the optimal state values V*
    Q : np.ndarray, shape (48, 4)    the optimal action values Q*[s, a] = q_value(P, V, s, a, gamma)
    n_sweeps : int                   the number of sweeps, counting every sweep, including the last one
                                     (the one in which no value changed by theta or more)
    """
    V = np.zeros(N_STATES)
    n_sweeps = 0
    ## (*) TODO (A2): the sweeps.  Update V in place, and count the sweeps in n_sweeps.
    #
    #
    pass  # for now
    Q = np.array([[q_value(P, V, s, a, gamma) for a in range(N_ACTIONS)] for s in range(N_STATES)])
    Q[GOAL] = 0.0
    return V, Q, n_sweeps


# =============================================================================
# Part 2. Model-free control agents
# =============================================================================
class Agent:
    """
    Base class of the three agents: a Q-table and an epsilon-greedy policy.
    The Q-table is a 48 x 4 numpy array of zeros, as in Sutton & Barto, Example 6.6.
    All randomness must use self.rng (so that runs are reproducible from the seed).

    During training, cliff_utils.run_episode calls
        update(s, a, r, s_next, a_next, terminated)   after every step, and
        end_episode()                                  once at the end of every episode.
    """
    needs_next_action = False   # SARSA sets this to True: its update uses A', chosen BEFORE the update

    def __init__(self, alpha=0.5, gamma=1.0, epsilon=0.1, seed=None):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = np.zeros((N_STATES, N_ACTIONS))
        self.rng = np.random.default_rng(seed)

    def greedy_action(self, s):
        """
        Return an action with the largest Q[s, a].  Ties must be broken UNIFORMLY AT RANDOM
        (np.argmax always returns the first maximum, which here would mean "up" for every
        unvisited state).
        """
        ## (*) TODO (B1)
        #
        #
        return int(self.rng.integers(N_ACTIONS))  # for now (random)

    def select_action(self, s):
        """
        epsilon-greedy action selection: with probability epsilon a uniformly random action
        (any of the 4, including the greedy one), otherwise greedy_action(s).
        """
        ## (*) TODO (B2)
        #
        #
        return int(self.rng.integers(N_ACTIONS))  # for now (random)

    def update(self, s, a, r, s_next, a_next, terminated):
        """Called after every step (s, a, r, s_next).  a_next is only used by SARSA."""
        raise NotImplementedError

    def end_episode(self):
        """Called once at the end of every training episode.  The TD agents have nothing to do here."""
        pass


class SARSAAgent(Agent):
    """On-policy TD control (Lecture 5, SARSA)."""
    needs_next_action = True

    def update(self, s, a, r, s_next, a_next, terminated):
        """
        Q(S,A) <- Q(S,A) + alpha * [ R + gamma * Q(S',A') - Q(S,A) ]
        If the transition terminated the episode, the target is just R.
        """
        ## (*) TODO (C1)
        #
        #
        pass  # for now


class QLearningAgent(Agent):
    """Off-policy TD control (Lecture 5, Q-learning)."""

    def update(self, s, a, r, s_next, a_next, terminated):
        """
        Q(S,A) <- Q(S,A) + alpha * [ R + gamma * max_a Q(S',a) - Q(S,A) ]
        If the transition terminated the episode, the target is just R.  (a_next is not used.)
        """
        ## (*) TODO (C2)
        #
        #
        pass  # for now


class MonteCarloAgent(Agent):
    """
    On-policy first-visit Monte Carlo control with an epsilon-greedy policy
    (Lecture 4; Sutton & Barto, Section 5.4).  Q is changed only at the END of an episode.

    alpha = a number  : constant-alpha MC,  Q(S,A) <- Q(S,A) + alpha * [ G - Q(S,A) ]   (Section 6.1)
    alpha = None      : sample averages,    Q(S,A) <- Q(S,A) + (1 / N(S,A)) * [ G - Q(S,A) ]
                        where N(S,A) counts the first visits of (S,A) so far   (Section 5.4)
    """

    def __init__(self, alpha=0.1, gamma=1.0, epsilon=0.1, seed=None):
        super().__init__(alpha=alpha, gamma=gamma, epsilon=epsilon, seed=seed)
        self.N = np.zeros((N_STATES, N_ACTIONS))    # first-visit counts, for alpha = None
        self.episode = []                           # the (s, a, r) of the current episode

    def update(self, s, a, r, s_next, a_next, terminated):
        """Monte Carlo does not learn during the episode: it only remembers the step."""
        self.episode.append((s, a, r))

    def end_episode(self):
        """
        Go through self.episode BACKWARDS, computing the return  G <- gamma * G + R_{t+1}.
        Update Q(S_t, A_t) towards G only at the FIRST visit of (S_t, A_t) in the episode.
        Use the step size self.alpha, or 1 / N(S_t, A_t) if self.alpha is None.
        (If a training episode was cut off before reaching G, this still runs, with the partial return.)
        """
        ## (*) TODO (C3)
        #
        #
        pass  # for now
        self.episode = []
