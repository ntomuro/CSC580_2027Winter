"""
CSC 580 HW#3 "Agent.py" -- Class Agent, which performs Temporal Difference (TD) Q-Learning.

Name:
Student ID:
"""
import random
import numpy as np

# For randomness use only the functions of the modules 'random' and 'np.random' (for example
# random.random(), random.choice(), np.random.choice()): QLearning.py seeds them, so every run
# can be reproduced. Do not create your own generator (random.Random(), np.random.default_rng()).

class Agent:
    """
    An AI agent which controls the snake's movements.
    """
    def __init__(self, env, params):
        self.env = env
        self.action_space = env.action_space  # 4 actions for SnakeGame
        self.state_space = env.state_space    # 12 features for SnakeGame
        self.gamma = params['gamma']
        self.alpha = params['alpha']
        self.epsilon = params['epsilon']
        self.epsilon_min = params['epsilon_min']
        self.epsilon_decay = params['epsilon_decay']
        ## TO-DO: Choose your data structure to hold the Q table and initialize it
        ## (all Q-values start at 0)
        self.Q = None


    @staticmethod
    def state_to_int(state_list):
        """ Map state as a list of binary digits, e.g. [0,1,0,0,1,1,1] to an integer."""
        return int("".join(str(x) for x in state_list), 2)

    @staticmethod
    def state_to_str(state_list):
        """ Map state as a list of binary digits, e.g. [0,1,0,0,1,1,1], to a string e.g. '0100111'. """
        return "".join(str(x) for x in state_list)

    @staticmethod
    def binstr_to_int(state_str):
        """ Map a state binary string, e.g. '0100111', to an integer."""
        return int(state_str, 2)

    # (A)
    def init_state(self, state):
        """
        Called once, with the first state of a run. Create the state's entry in self.Q if
        your data structure needs one (e.g. a dictionary); otherwise you may leave it empty.
        The Q-values of a new state are all 0.
        Note: every other state appears for the first time in select_action(),
        select_greedy() or update_Qtable(), so those functions must handle unseen states too.
        """
        #
        #
        pass # for now

    # (A)
    def select_action(self, state):
        """
        Do the epsilon-greedy action selection: with probability self.epsilon, a random
        action; otherwise the greedy action, by calling select_greedy().
        Note: 'state' is an original list of binary digits.
        """
        #
        #
        return np.random.choice(self.action_space) # for now

    # (A)
    def select_greedy(self, state):
        """
        Greedy choice of action based on the Q-table: an action with the largest Q-value.
        Ties MUST be broken randomly (all actions with the largest Q-value equally likely).
        np.argmax() alone always returns the first one, e.g. 'up' in every unseen state.
        """
        #
        #
        return np.random.choice(self.action_space) # for now

    # (A)
    def update_Qtable(self, state, action, reward, next_state):
        """
        Update the Q-table (and anything else necessary) after an action is taken,
        by the TD Q-learning update rule.
        Note that both 'state' and 'next_state' are an original list of binary digits.
        """
        #
        #

        # update the epsilon at the end
        self.adjust_epsilon()

    # (A)
    def num_states_visited(self):
        """
        Returns the number of distinct states in the Q-table: states the agent has seen
        (during training, or loaded by read_qtable()). If your Q-table has a row for every
        possible state from the start, count only the rows that were ever updated or loaded.
        """
        #
        #
        return 0 # for now

    # (A)
    def write_qtable(self, filepath):
        """
        Write the content of the Q-table to a csv file, one line per (state, action) pair:
            state, action, value
        where 'state' is the integer given by state_to_int() and 'action' is 0-3.
        Lines must be sorted by state, then by action. Write only states in the table
        (see num_states_visited()), all four actions for each. No header line.
        Write the values at FULL precision, e.g. repr(float(value)), not rounded: a table
        read back by read_qtable() must play exactly like the table in memory.
        """
        #
        #
        pass # for now

    # (A)
    def read_qtable(self, filepath):
        """
        Read in a Q-table saved by write_qtable() into self.Q, so that select_greedy()
        can use it. States not in the file are unseen states.
        """
        #
        #
        pass # for now


    def adjust_epsilon(self):
        """ Implements the epsilon decay. """
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
