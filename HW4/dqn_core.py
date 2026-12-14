"""
CSC 580 AI II (Winter 2027)  HW#4: dqn_core.py  -- the core of DQN

Name:
Student ID:

Complete the places marked "(*) TODO", labeled (A1)-(D2). Do not change anything else
(names, arguments, return values): the notebook and the grader call these functions.

  (A1) ReplayBuffer.push      store one transition (circular buffer)
  (A2) ReplayBuffer.sample    a uniformly random minibatch
  (B)  DQN.forward            the Q-network: pixels -> one Q-value per action
  (C1) epsilon_by_step        the linear epsilon schedule
  (C2) select_action          epsilon-greedy action selection
  (D1) td_targets             y = r + gamma * (1 - done) * max_a' Q_target(s', a')
  (D2) dqn_loss               Huber loss between Q(s, a) and the TD targets

The training loop that calls these functions is train() in pong_utils.py: read it.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ (A) replay buffer
class ReplayBuffer:
    """Experience replay: a fixed-size circular buffer of transitions (s, a, r, s', done).

    The arrays are allocated once, in __init__. `pos` is the index where the NEXT transition
    is written; `size` is the number of transitions stored so far (at most `capacity`).
    When the buffer is full, a new transition overwrites the oldest one.

    States are stacks of 4 grayscale 84x84 frames, stored as uint8 (0-255) to save memory:
    100,000 transitions take about 5.6 GB.
    """

    def __init__(self, capacity, state_shape=(4, 84, 84)):
        self.capacity = capacity
        self.states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.next_states = np.zeros((capacity, *state_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, done):
        """Store one transition at index `pos`, then advance `pos` (wrapping around to 0
        after the last slot) and update `size` (never more than `capacity`)."""
        ## (*) TODO (A1)
        #
        #
        raise NotImplementedError("(A1) ReplayBuffer.push")

    def sample(self, batch_size, rng):
        """Return a minibatch of `batch_size` transitions drawn uniformly at random (with
        replacement) from the `size` transitions stored, as five numpy arrays:
            states (B,4,84,84) uint8, actions (B,) int64, rewards (B,) float32,
            next_states (B,4,84,84) uint8, dones (B,) float32
        Draw the indices with ONE call: rng.integers(0, self.size, batch_size)
        (rng is a numpy Generator; using it makes your runs reproducible)."""
        ## (*) TODO (A2)
        #
        #
        raise NotImplementedError("(A2) ReplayBuffer.sample")

    def __len__(self):
        return self.size


# ------------------------------------------------------------------ (B) the Q-network
class DQN(nn.Module):
    """The network of the Nature DQN paper (Mnih et al., 2015).

    Input : a batch of stacked frames, shape (B, 4, 84, 84), pixel values 0-255 (uint8 or float)
    Output: Q-values, shape (B, n_actions)

    Do not change __init__: the provided checkpoint (pong_dqn_300k.pt) was saved from exactly
    these layers.
    """

    def __init__(self, n_actions):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),    # -> 32 x 20 x 20
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),   # -> 64 x 9 x 9
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),   # -> 64 x 7 x 7
        )
        self.fc = nn.Sequential(
            nn.Linear(7 * 7 * 64, 512), nn.ReLU(),
            nn.Linear(512, n_actions),
        )

    def forward(self, x):
        """Convert x to float and scale the pixels to [0, 1]; apply self.conv; flatten each
        sample to one vector of 7*7*64 = 3136 numbers (keep the batch dimension); apply
        self.fc; return the result, shape (B, n_actions)."""
        ## (*) TODO (B)
        #
        #
        raise NotImplementedError("(B) DQN.forward")


# ------------------------------------------------------------------ (C) exploration
def epsilon_by_step(step, eps_start, eps_end, decay_steps):
    """Linear schedule: eps_start at step 0, decreasing linearly to eps_end at step
    `decay_steps`, and eps_end from then on. Return a float.
    Example: (step=50_000, 1.0, 0.01, 100_000) -> 0.505"""
    ## (*) TODO (C1)
    #
    #
    raise NotImplementedError("(C1) epsilon_by_step")


def select_action(q_net, state, eps, n_actions, rng, device):
    """Epsilon-greedy. With probability eps, a uniformly random action; otherwise the action
    with the largest Q-value. `state` is ONE stack of frames, a numpy array (4, 84, 84).
    Use the random numbers in exactly this order, so that runs are reproducible:
        first  rng.random() < eps          decides between exploring and acting greedily,
        then   int(rng.integers(n_actions)) picks the random action (only when exploring).
    For the greedy action, add a batch dimension, run q_net under torch.no_grad(), and
    return the argmax as a Python int."""
    ## (*) TODO (C2)
    #
    #
    raise NotImplementedError("(C2) select_action")


# ------------------------------------------------------------------ (D) the TD target and the loss
def td_targets(rewards, next_q_target, dones, gamma):
    """The DQN targets  y_j = r_j + gamma * (1 - done_j) * max_a' Q_target(s'_j, a').
    rewards (B,), dones (B,) float 0/1, next_q_target (B, n_actions) = target_net(next_states).
    Return a tensor of shape (B,)."""
    ## (*) TODO (D1)
    #
    #
    raise NotImplementedError("(D1) td_targets")


def dqn_loss(q_net, target_net, states, actions, rewards, next_states, dones, gamma):
    """The DQN loss on one minibatch (all arguments are tensors on the same device):
      1. Q(s_j, a_j): the output of q_net(states) for the action actually taken
         (hint: .gather(1, actions.unsqueeze(1)).squeeze(1)), shape (B,);
      2. the targets y_j: td_targets() on target_net(next_states), computed under
         torch.no_grad() (the target is a fixed number: no gradient flows into it);
      3. return the Huber loss F.smooth_l1_loss(Q(s_j, a_j), y_j), averaged over the batch."""
    ## (*) TODO (D2)
    #
    #
    raise NotImplementedError("(D2) dqn_loss")
