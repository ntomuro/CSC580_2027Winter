"""
CSC 580 HW#5 "pg_core.py" -- the core computations of REINFORCE, actor-critic with GAE, and PPO.

Name:
Student ID:
Course: CSC 580
Assignment: HW#5

Fill in every place marked "(*) TODO". Do not change function names or signatures:
pg_utils.py (the training loops) and the notebook hw5_policy_gradients.ipynb call them.
Every function here is short (1 to 10 lines).
"""
import numpy as np
import torch


# =============================================================================
# Part 1. REINFORCE (Lecture 7)
# =============================================================================
def rewards_to_go(rewards, gamma):
    """
    The return from every time step of ONE episode:  G_t = r_{t+1} + gamma * G_{t+1},  with G after the last step = 0.
    rewards: np.ndarray of shape (T,), the rewards r_1, ..., r_T.   Returns an np.ndarray of shape (T,).
    Example: rewards_to_go([1, 1, 1], 0.9) = [2.71, 1.9, 1.0]
    """
    ## (*) TODO (A1): one backward pass.
    #
    #
    return np.zeros(len(rewards), dtype=np.float32)  # for now


def reinforce_weights(rewards, variant, gamma, values=None):
    """
    The weight Psi_t of every step of ONE episode in the policy gradient  sum_t grad log pi(a_t|s_t) * Psi_t :
      "vanilla"      : Psi_t = G_0, the return of the WHOLE episode, for every t
      "reward_to_go" : Psi_t = G_t
      "baseline"     : Psi_t = G_t - V(s_t),  where values[t] = V(s_t) is given (np.ndarray of shape (T,))
    Returns an np.ndarray of shape (T,).
    """
    ## (*) TODO (A2): use rewards_to_go.
    #
    #
    return np.zeros(len(rewards), dtype=np.float32)  # for now


def reinforce_loss(logp, weights, n_episodes):
    """
    The pseudo-loss whose gradient is MINUS the policy-gradient estimate (PyTorch minimizes):
        loss = - (1 / N) * sum over all steps of all N episodes of  log pi(a_t|s_t) * Psi_t
    logp   : torch tensor of log pi(a_t|s_t) for all steps of the batch (it carries the gradient)
    weights: torch tensor of the Psi_t, same shape (constants: no gradient may flow into them)
    Returns a scalar tensor.
    """
    ## (*) TODO (A3): one line.
    #
    #
    return (logp * 0.0).sum()  # for now


# =============================================================================
# Part 2. Actor-critic with Generalized Advantage Estimation (Lecture 7-1)
# =============================================================================
def compute_gae(rewards, values, dones, gamma, lam):
    """
    GAE for a rollout of K parallel workers.
      rewards, dones : tensors of shape [T, K]   (dones[t] = 1.0 if the episode ended at step t)
      values         : tensor of shape [T+1, K]  (values[T] = V(s_T), the state after the last step, for bootstrapping)
    Backwards in t:
        delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
        A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    Returns (advantages [T, K], returns [T, K]) where returns = advantages + values[:T] (the critic's targets).
    """
    ## (*) TODO (B1)
    #
    #
    return torch.zeros_like(rewards), torch.zeros_like(rewards)  # for now


# =============================================================================
# Part 3. PPO (Lecture 7-2)
# =============================================================================
def ppo_policy_loss(logp_new, logp_old, adv, clip):
    """
    The PPO policy loss on a minibatch (to be MINIMIZED):
        ratio = pi_new(a|s) / pi_old(a|s) = exp(logp_new - logp_old)
        clip = a number:  loss = - mean( min( ratio * adv, clip(ratio, 1 - clip, 1 + clip) * adv ) )
        clip = None    :  loss = - mean( ratio * adv )          (the unclipped surrogate, no trust region)
    logp_new carries the gradient; logp_old and adv are constants.  Returns a scalar tensor.
    """
    ## (*) TODO (C1)
    #
    #
    return (logp_new * 0.0).sum()  # for now


def approx_kl(logp_new, logp_old):
    """
    An estimate of KL(pi_old || pi_new) from samples drawn with pi_old:
        mean( (ratio - 1) - log(ratio) ),   ratio = exp(logp_new - logp_old).
    (Each term is >= 0.)  Returns a scalar tensor.
    """
    ## (*) TODO (C2): one or two lines.
    #
    #
    return torch.tensor(0.0)  # for now
