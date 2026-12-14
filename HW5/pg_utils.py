"""
CSC 580 HW#5 "pg_utils.py" -- networks, environments, training loops, evaluation and plots
for the policy-gradient assignment.

This file is COMPLETE.  You do not need to change it (but read it: it defines exactly how
training and evaluation are done).  The training loops call YOUR functions in pg_core.py.
"""
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
import matplotlib.pyplot as plt

import pg_core as core


# -----------------------------------------------------------------------------
# Networks
# -----------------------------------------------------------------------------
def mlp(in_dim, out_dim, hidden=64):
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(),
                         nn.Linear(hidden, hidden), nn.Tanh(),
                         nn.Linear(hidden, out_dim))


class Policy(nn.Module):
    """pi_theta(a|s) for discrete actions: the network outputs one logit per action."""
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.net = mlp(obs_dim, n_actions)

    def dist(self, s):
        return torch.distributions.Categorical(logits=self.net(s))


class Value(nn.Module):
    """V_w(s), the baseline of REINFORCE."""
    def __init__(self, obs_dim):
        super().__init__()
        self.net = mlp(obs_dim, 1)

    def forward(self, s):
        return self.net(s).squeeze(-1)


class ActorCritic(nn.Module):
    """Separate actor (logits) and critic (V) networks, used by A2C and PPO."""
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.actor = mlp(obs_dim, n_actions)
        self.critic = mlp(obs_dim, 1)

    def dist(self, s):
        return torch.distributions.Categorical(logits=self.actor(s))

    def value(self, s):
        return self.critic(s).squeeze(-1)


def env_dims(env_id):
    env = gym.make(env_id)
    dims = env.observation_space.shape[0], env.action_space.n
    env.close()
    return dims


# -----------------------------------------------------------------------------
# Evaluation (all parts): the policy WITHOUT sampling
# -----------------------------------------------------------------------------
def evaluate(model, env_id="CartPole-v1", n_episodes=10, seed=10_000):
    """Mean return of the DETERMINISTIC policy a = argmax_a pi(a|s) (no learning).
    model: a Policy or an ActorCritic (anything with .dist(s))."""
    env = gym.make(env_id)
    totals = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                a = int(model.dist(torch.as_tensor(obs, dtype=torch.float32)).probs.argmax())
            obs, r, terminated, truncated, _ = env.step(a)
            total += r
            done = terminated or truncated
        totals.append(total)
    env.close()
    return float(np.mean(totals))


# -----------------------------------------------------------------------------
# Part 1. REINFORCE
# -----------------------------------------------------------------------------
def run_episode(env, policy):
    """One episode with actions SAMPLED from the policy. Returns (states, actions, rewards) as numpy arrays."""
    states, actions, rewards = [], [], []
    obs, _ = env.reset()
    done = False
    while not done:
        with torch.no_grad():
            a = policy.dist(torch.as_tensor(obs, dtype=torch.float32)).sample().item()
        next_obs, r, terminated, truncated, _ = env.step(a)
        states.append(obs); actions.append(a); rewards.append(r)
        obs, done = next_obs, terminated or truncated      # (the time limit is treated like a termination)
    return np.array(states, dtype=np.float32), np.array(actions), np.array(rewards, dtype=np.float32)


def reinforce_batch_loss(policy, batch, variant, gamma, value=None):
    """The REINFORCE pseudo-loss of a batch of episodes, using YOUR reinforce_weights and reinforce_loss."""
    S = torch.as_tensor(np.concatenate([b[0] for b in batch]))
    A = torch.as_tensor(np.concatenate([b[1] for b in batch]))
    logp = policy.dist(S).log_prob(A)
    w = []
    for states, actions, rewards in batch:
        values = None
        if variant == "baseline":
            with torch.no_grad():
                values = value(torch.as_tensor(states)).numpy()
        w.append(core.reinforce_weights(rewards, variant, gamma, values=values))
    w = torch.as_tensor(np.concatenate(w).astype(np.float32))
    return core.reinforce_loss(logp, w, len(batch))


def value_loss(value, batch, gamma):
    """Regression of V_w(s_t) on the observed returns G_t."""
    S = torch.as_tensor(np.concatenate([b[0] for b in batch]))
    G = torch.as_tensor(np.concatenate([core.rewards_to_go(b[2], gamma) for b in batch]).astype(np.float32))
    return ((value(S) - G) ** 2).mean()


def train_reinforce(variant, env_id="CartPole-v1", iterations=60, episodes_per_update=10, gamma=0.99,
                    lr=5e-3, lr_value=1e-2, seed=0):
    """
    REINFORCE: each iteration samples `episodes_per_update` episodes, then takes ONE gradient step.
    variant: "vanilla", "reward_to_go" or "baseline" (the baseline V_w is fitted with 5 steps per iteration).
    Returns {'finished': [(env steps so far, return) for every episode], 'policy', 'value'}.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    env = gym.make(env_id); env.reset(seed=seed)
    obs_dim, n_actions = env_dims(env_id)
    policy = Policy(obs_dim, n_actions)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    value = Value(obs_dim) if variant == "baseline" else None
    vopt = torch.optim.Adam(value.parameters(), lr=lr_value) if value is not None else None
    finished, steps = [], 0
    for it in range(iterations):
        batch = [run_episode(env, policy) for _ in range(episodes_per_update)]
        loss = reinforce_batch_loss(policy, batch, variant, gamma, value)
        opt.zero_grad(); loss.backward(); opt.step()
        if value is not None:
            for _ in range(5):
                vl = value_loss(value, batch, gamma)
                vopt.zero_grad(); vl.backward(); vopt.step()
        for b in batch:
            steps += len(b[2]); finished.append((steps, float(b[2].sum())))
    env.close()
    return {"finished": finished, "policy": policy, "value": value}


def gradient_variance(variants=("vanilla", "reward_to_go", "baseline"), env_id="CartPole-v1", gamma=0.99,
                      pretrain_iterations=15, repeats=30, episodes_per_update=10, seed=100):
    """
    Freeze one partly trained policy (and baseline), sample `repeats` independent batches, and compute the
    gradient estimate of every variant ON THE SAME BATCHES.  Returns ({variant: (total variance, signal/noise)},
    average return of the frozen policy).
      total variance = sum_j Var[g_j] over all parameters j;   signal/noise = ||E[g]||^2 / total variance.
    """
    pre = train_reinforce("baseline", env_id=env_id, iterations=pretrain_iterations, gamma=gamma, seed=seed)
    policy, value = pre["policy"], pre["value"]
    env = gym.make(env_id); env.reset(seed=seed + 1)
    grads = {v: [] for v in variants}
    lengths = []
    for _ in range(repeats):
        batch = [run_episode(env, policy) for _ in range(episodes_per_update)]
        lengths += [len(b[2]) for b in batch]
        for v in variants:
            policy.zero_grad()
            reinforce_batch_loss(policy, batch, v, gamma, value).backward()
            grads[v].append(torch.cat([p.grad.flatten() for p in policy.parameters()]).clone())
    env.close()
    out = {}
    for v, g in grads.items():
        g = torch.stack(g)
        var = g.var(0).sum().item()
        out[v] = (var, (g.mean(0).norm() ** 2).item() / var)
    return out, float(np.mean(lengths))


# -----------------------------------------------------------------------------
# Parts 2 and 3. Parallel workers, rollouts, A2C and PPO
# -----------------------------------------------------------------------------
class Workers:
    """K copies of the environment, stepped together (synchronous, like A2C)."""
    def __init__(self, env_id, k, seed):
        self.envs = [gym.make(env_id) for _ in range(k)]
        self.obs = np.stack([e.reset(seed=seed + i)[0] for i, e in enumerate(self.envs)]).astype(np.float32)
        self.ep_return = np.zeros(k)
        self.finished = []                 # (env steps so far, return) of every completed episode
        self.steps = 0

    def step(self, actions):
        k = len(self.envs)
        rewards, dones = np.zeros(k, np.float32), np.zeros(k, np.float32)
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            o, r, terminated, truncated, _ = env.step(int(a))
            self.ep_return[i] += r
            rewards[i] = r
            if terminated or truncated:     # simplification: the time limit is treated like a termination
                dones[i] = 1.0
                self.finished.append((self.steps + k, self.ep_return[i]))
                self.ep_return[i] = 0.0
                o, _ = env.reset()
            self.obs[i] = o
        self.steps += k
        return rewards, dones


def collect_rollout(workers, agent, n_steps):
    """Run every worker for n_steps with the current policy (pi_old).
    Returns tensors of shape [n_steps, K]: obs (with a last dim), actions, log pi_old(a|s), rewards, dones,
    and values of shape [n_steps + 1, K] (the last row is V(s_T), for bootstrapping)."""
    obs, actions, logps, rewards, dones, values = [], [], [], [], [], []
    for _ in range(n_steps):
        s = torch.as_tensor(workers.obs).clone()
        with torch.no_grad():
            dist = agent.dist(s)
            a = dist.sample()
            values.append(agent.value(s))
            logps.append(dist.log_prob(a))
        r, d = workers.step(a.numpy())
        obs.append(s); actions.append(a)
        rewards.append(torch.as_tensor(r)); dones.append(torch.as_tensor(d))
    with torch.no_grad():
        values.append(agent.value(torch.as_tensor(workers.obs)))
    return (torch.stack(obs), torch.stack(actions), torch.stack(logps),
            torch.stack(rewards), torch.stack(dones), torch.stack(values))


def train_a2c(lam, env_id="CartPole-v1", total_steps=150_000, n_envs=8, n_steps=16, gamma=0.99, lr=1e-3,
              vf_coef=0.5, ent_coef=0.01, max_grad_norm=0.5, seed=0, gae_fn=None):
    """
    A2C with GAE(lambda): every rollout of n_envs x n_steps transitions gives ONE gradient step on
        actor loss + vf_coef * critic loss - ent_coef * entropy.
    gae_fn: the function that computes the advantages; None means YOUR core.compute_gae
            (write-up question 6 passes modified copies of it).
    Returns {'finished': [(env steps, return), ...], 'agent'}.
    """
    gae_fn = gae_fn or core.compute_gae
    torch.manual_seed(seed); np.random.seed(seed)
    workers = Workers(env_id, n_envs, seed)
    agent = ActorCritic(*env_dims(env_id))
    opt = torch.optim.Adam(agent.parameters(), lr=lr)
    for update in range(total_steps // (n_envs * n_steps)):
        obs, actions, _, rewards, dones, values = collect_rollout(workers, agent, n_steps)
        adv, returns = gae_fn(rewards, values, dones, gamma, lam)
        S, A = obs.reshape(-1, obs.shape[-1]), actions.reshape(-1)
        adv, returns = adv.reshape(-1), returns.reshape(-1)
        dist = agent.dist(S)
        actor_loss = -(dist.log_prob(A) * adv).mean()
        critic_loss = ((agent.value(S) - returns) ** 2).mean()
        loss = actor_loss + vf_coef * critic_loss - ent_coef * dist.entropy().mean()
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        opt.step()
    return {"finished": workers.finished, "agent": agent}


def ppo_update(agent, opt, batch, n_epochs, minibatch, clip, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
               normalize_adv=True):
    """K = n_epochs passes of minibatch SGD over one batch, with YOUR ppo_policy_loss.
    Returns (approx KL, clip fraction) on the whole batch after the update."""
    obs, actions, logp_old, adv, returns = batch
    if normalize_adv:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = len(obs)
    for epoch in range(n_epochs):
        perm = torch.randperm(n)
        for start in range(0, n, minibatch):
            idx = perm[start:start + minibatch]
            dist = agent.dist(obs[idx])
            pg_loss = core.ppo_policy_loss(dist.log_prob(actions[idx]), logp_old[idx], adv[idx], clip)
            v_loss = ((agent.value(obs[idx]) - returns[idx]) ** 2).mean()
            loss = pg_loss + vf_coef * v_loss - ent_coef * dist.entropy().mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
            opt.step()
    with torch.no_grad():
        logp_new = agent.dist(obs).log_prob(actions)
        kl = float(core.approx_kl(logp_new, logp_old))
        clip_frac = float(((torch.exp(logp_new - logp_old) - 1).abs() > (clip or 0.2)).float().mean())
    return kl, clip_frac


def train_ppo(n_epochs=10, minibatch=64, clip=0.2, env_id="CartPole-v1", total_steps=100_000, n_envs=8,
              n_steps=64, gamma=0.99, lam=0.95, lr=3e-4, vf_coef=0.5, ent_coef=0.0, max_grad_norm=0.5,
              normalize_adv=True, seed=0):
    """
    PPO: every rollout of n_envs x n_steps transitions is reused for n_epochs epochs of minibatch SGD.
    clip=None gives the unclipped surrogate; n_epochs=1 with minibatch=n_envs*n_steps is A2C-like (one step per batch).
    Returns {'finished': [(env steps, return), ...], 'kl': array [n_updates, 2] of (approx KL, clip fraction), 'agent'}.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    workers = Workers(env_id, n_envs, seed)
    agent = ActorCritic(*env_dims(env_id))
    opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
    kls = []
    flat = lambda x: x.reshape(-1, *x.shape[2:])
    for update in range(total_steps // (n_envs * n_steps)):
        obs, actions, logps, rewards, dones, values = collect_rollout(workers, agent, n_steps)
        adv, returns = core.compute_gae(rewards, values, dones, gamma, lam)
        batch = (flat(obs), flat(actions), flat(logps), flat(adv), flat(returns))
        kls.append(ppo_update(agent, opt, batch, n_epochs, minibatch, clip, vf_coef, ent_coef, max_grad_norm,
                              normalize_adv))
    return {"finished": workers.finished, "kl": np.array(kls), "agent": agent}


# -----------------------------------------------------------------------------
# Running several seeds, summaries and plots
# -----------------------------------------------------------------------------
def run_seeds(train_fn, seeds, label="", **kwargs):
    """train_fn(seed=s, **kwargs) for every seed; prints the time.  Returns the list of results."""
    t = time.time()
    out = [train_fn(seed=s, **kwargs) for s in seeds]
    print("%-32s %d seeds in %5.1f s" % (label, len(seeds), time.time() - t))
    return out


def curve(finished, grid, window=20):
    """Moving average (over `window` episodes) of the episode return, interpolated on a grid of env steps."""
    steps = np.array([s for s, _ in finished], dtype=float); rets = np.array([r for _, r in finished], dtype=float)
    sm = np.array([rets[max(0, i - window + 1): i + 1].mean() for i in range(len(rets))])
    return np.interp(grid, steps, sm, left=np.nan)


def steps_to_reach(finished, target=475.0, window=20):
    """The first env step at which the moving average of the return reaches `target` (np.nan if never)."""
    rets = [r for _, r in finished]
    for i, (s, _) in enumerate(finished):
        if i + 1 >= window and np.mean(rets[i + 1 - window: i + 1]) >= target:
            return s
    return np.nan


def plot_runs(runs_by_name, total_steps, title="", ax=None, target=500):
    """Learning curves: mean over seeds (line) and min-max over seeds (band), against environment steps."""
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    grid = np.linspace(0, total_steps, 200)
    for name, runs in runs_by_name.items():
        curves = np.array([curve(r["finished"], grid) for r in runs])
        with warnings.catch_warnings():           # grid points before the first finished episode are NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            line, = ax.plot(grid, np.nanmean(curves, 0), label=name)
            ax.fill_between(grid, np.nanmin(curves, 0), np.nanmax(curves, 0), alpha=.15, color=line.get_color())
    if target is not None:
        ax.axhline(target, color="gray", ls=":", lw=1)
    ax.set_xlabel("environment steps"); ax.set_ylabel("episode return (moving avg of 20)")
    ax.set_title(title); ax.grid(alpha=.3); ax.legend(fontsize=8)
    return ax


def best_config(runs_by_name):
    """The name of the configuration with the highest mean training return over the last 20 episodes."""
    return max(runs_by_name, key=lambda k: np.mean([np.mean([r for _, r in x["finished"][-20:]]) for x in runs_by_name[k]]))


def drops(finished, window=20):
    """Collapse of one run: (peak of the moving average, env step of the peak, lowest moving average AFTER the peak)."""
    steps = [s for s, _ in finished]; rets = np.array([r for _, r in finished], dtype=float)
    first = min(window, len(rets)) - 1          # full windows only
    sm = np.array([rets[max(0, i - window + 1): i + 1].mean() for i in range(first, len(rets))])
    i = int(np.argmax(sm))
    return float(sm[i]), int(steps[first + i]), float(sm[i:].min())


def drop_table(runs_by_name, big=200.0):
    """For every run: the peak of its learning curve (moving average of 20 episodes) and the lowest point after
    the peak. A drop larger than `big` means the run learned and then collapsed."""
    print("%-30s %5s %8s %10s %14s %7s" % ("", "seed", "peak", "at step", "lowest after", "drop"))
    n_big = n = 0
    for name, runs in runs_by_name.items():
        for i, x in enumerate(runs):
            peak, at, low = drops(x["finished"])
            print("%-30s %5d %8.1f %10d %14.1f %7.1f" % (name, i, peak, at, low, peak - low))
            n += 1; n_big += peak - low > big
    print("runs with a drop larger than %g: %d of %d" % (big, n_big, n))


def save_results(path, **groups):
    """Save the raw results of all runs (episode returns, KL, evaluation returns and network weights) to an .npz
    file. Submit it with the notebook: the grader recomputes your tables from it.
    Every keyword is a group: {configuration: [run dicts]}, {name: numbers}, or a single number or string."""
    arrays, n = {}, 0
    for g, val in groups.items():
        if val is None:
            continue
        if not isinstance(val, dict):
            arrays[g] = np.array(str(val)) if isinstance(val, str) else np.asarray(val, dtype=float)
            continue
        for cfg, runs in val.items():
            if not (isinstance(runs, list) and runs and isinstance(runs[0], dict)):
                arrays["%s|%s" % (g, cfg)] = np.asarray(runs, dtype=float)
                continue
            for i, x in enumerate(runs):
                key = "%s|%s|%d|" % (g, cfg, i)
                arrays[key + "finished"] = np.asarray(x["finished"], dtype=float).reshape(-1, 2)
                for k in ("kl", "eval"):
                    if k in x:
                        arrays[key + k] = np.asarray(x[k], dtype=float)
                model = x.get("agent", x.get("policy"))
                if isinstance(model, nn.Module):
                    arrays[key + "kind"] = np.array(type(model).__name__)
                    for k, v in model.state_dict().items():
                        arrays[key + "w|" + k] = v.detach().cpu().numpy()
                n += 1
    np.savez_compressed(path, **arrays)
    print("saved %d runs to %s" % (n, path))


def summary_table(runs_by_name, env_id="CartPole-v1", target=475.0):
    """For every configuration: training return of the last 20 episodes, evaluation return of the final
    deterministic policy (10 episodes), and env steps until the moving average first reaches `target`
    (median over seeds; 'never' counts how many seeds never reach it)."""
    print("%-30s %16s %18s %20s" % ("", "training return", "evaluation return", "steps to reach %g" % target))
    print("%-30s %16s %18s %20s" % ("", "(last 20 eps)", "(deterministic)", "(median; never)"))
    for name, runs in runs_by_name.items():
        train_ret = [np.mean([r for _, r in x["finished"][-20:]]) for x in runs]
        model = lambda x: x.get("agent", x.get("policy"))
        ev = [evaluate(model(x), env_id) for x in runs]
        for x, e in zip(runs, ev):
            x["eval"] = e                     # kept for save_results
        reach = np.array([steps_to_reach(x["finished"], target) for x in runs])
        med = np.nanmedian(reach) if np.isfinite(reach).any() else np.nan
        print("%-30s %9.1f +/- %4.1f %11.1f +/- %4.1f %13s; %d/%d" % (
            name, np.mean(train_ret), np.std(train_ret), np.mean(ev), np.std(ev),
            "-" if np.isnan(med) else "%.0f" % med, np.isnan(reach).sum(), len(runs)))
