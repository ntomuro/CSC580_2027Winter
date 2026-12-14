"""
CSC 580 AI II (Winter 2027)  HW#4: pong_utils.py  -- everything around DQN (complete; do not change)

  make_env()        Pong with the standard Atari preprocessing
  train()           the DQN training loop; it calls your functions in dqn_core.py
  evaluate()        play games with a fixed policy and count the paddle hits
  td_exercise()     the transitions for answer-sheet question 5
  plot_runs(), summary_table(), record_video(), load_q()

Read train() carefully: it is the DQN algorithm of the lecture, and the answer sheet asks about it.
"""
import glob, json, os, re, time
import numpy as np
import torch
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation

gym.register_envs(ale_py)

N_ACTIONS = 4                                   # 0 NOOP, 1 FIRE, 2 UP, 3 DOWN
ACTION_NAMES = ["NOOP", "FIRE", "UP", "DOWN"]

# The settings of the main run. Do not change them for Part 1.
CONFIG = dict(
    frame_skip=4,            # each action is repeated for 4 frames (one "step" = 4 frames)
    gamma=0.99,
    lr=1e-4,                 # Adam
    batch_size=32,
    buffer_size=100_000,
    learning_starts=10_000,  # after (re)starting, collect this many transitions before learning
    train_freq=4,            # one gradient step every 4 environment steps
    target_sync=1_000,       # copy q_net into target_net every 1,000 steps
    eps_start=1.0,           # epsilon: 1.0 at step 0 ...
    eps_end=0.01,            # ... down to 0.01 ...
    eps_decay_steps=100_000, # ... at step 100,000 (then 0.01; the 300k checkpoint is past it)
    max_grad_norm=10.0,
    eval_every=50_000,       # evaluate and save a checkpoint every 50,000 steps
    eval_games=5,
    eval_eps=0.05,           # evaluation games use epsilon = 0.05 (as in the Nature paper)
)


# ------------------------------------------------------------------ environment
class PongActions(gym.ActionWrapper):
    """Keep the first 4 of Pong's 6 actions: NOOP, FIRE, UP (RIGHT), DOWN (LEFT).
    (The other two, UP+FIRE and DOWN+FIRE, do the same as UP and DOWN.)"""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)

    def action(self, act):
        return int(act)


def make_env(frame_skip=4, noop_max=30):
    """Pong, preprocessed as in the Nature DQN paper:
      - each action is repeated for `frame_skip` frames, and the observation is the pixel-wise
        maximum of the last two frames (Atari sprites flicker);
      - each game starts with 0-30 random "no-op" frames, so that games differ;
      - frames are converted to grayscale and resized to 84 x 84;
      - the last 4 observations are stacked: a state has shape (4, 84, 84), uint8.
    Reward: +1 when you (the right, green paddle) win a point, -1 when the computer wins one.
    A game ends when one side reaches 21 points."""
    env = gym.make("PongNoFrameskip-v4")
    env = AtariPreprocessing(env, noop_max=noop_max, frame_skip=frame_skip, screen_size=84,
                             terminal_on_life_loss=False, grayscale_obs=True, scale_obs=False)
    env = PongActions(env)
    return FrameStackObservation(env, 4)


def default_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ------------------------------------------------------------------ hit counter
class HitCounter:
    """Counts paddle hits in one game, from the full-resolution color screen.

    The ball is the only object with the color (236, 236, 236). A hit by YOU (the right paddle)
    is a change of the ball's direction from moving right to moving left, on the right side of
    the field (x > 100 of 160); a hit by the computer is the opposite, on the left side (x < 60)."""

    def __init__(self):
        self.px = self.pdx = None
        self.hits = self.opp_hits = 0

    def update(self, rgb):
        f = rgb[34:194]                                   # the playing field (no score bar)
        ys, xs = np.nonzero((f[:, :, 0] == 236) & (f[:, :, 1] == 236) & (f[:, :, 2] == 236))
        if len(xs) == 0:                                  # no ball on screen (between points)
            self.px = self.pdx = None
            return
        x = xs.mean()
        if self.px is not None and x != self.px:
            dx = x - self.px
            if self.pdx is not None and self.pdx > 0 and dx < 0 and x > 100:
                self.hits += 1
            if self.pdx is not None and self.pdx < 0 and dx > 0 and x < 60:
                self.opp_hits += 1
            self.pdx = dx
        self.px = x


# ------------------------------------------------------------------ evaluation
def evaluate(q_net, n_games, seed, eps=0.05, frame_skip=4, core=None, frames=None):
    """Play `n_games` games with the epsilon-greedy policy of q_net (no learning).
    Game i uses env seed `seed + i` and its own exploration random numbers,
    np.random.default_rng(seed + i). The games are played by a copy of q_net on the CPU with
    one thread, so that the same network gives exactly the same games on any machine
    (GPUs compute slightly different Q-values, and a near-tie can then change an action).
    Returns a dict of lists: scores, hits (yours), opp_hits (the computer's), lens (steps).
    If `frames` is a list, the screens of the FIRST game are appended to it (for a video)."""
    import copy
    if core is None:
        import dqn_core as core
    cpu = torch.device("cpu")
    net = copy.deepcopy(q_net).to(cpu).eval()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    env = make_env(frame_skip=frame_skip)
    out = dict(scores=[], hits=[], opp_hits=[], lens=[])
    try:
        for i in range(n_games):
            rng = np.random.default_rng(seed + i)
            obs, _ = env.reset(seed=seed + i)
            hc, done, score, n = HitCounter(), False, 0.0, 0
            while not done:
                a = core.select_action(net, obs, eps, N_ACTIONS, rng, cpu)
                obs, r, term, trunc, _ = env.step(a)
                done, score, n = term or trunc, score + r, n + 1
                rgb = env.unwrapped.ale.getScreenRGB()
                hc.update(rgb)
                if frames is not None and i == 0:
                    frames.append(rgb)
            out["scores"].append(score); out["hits"].append(hc.hits)
            out["opp_hits"].append(hc.opp_hits); out["lens"].append(n)
    finally:
        env.close()
        torch.set_num_threads(threads)
    return out


_FIXED = {}
def fixed_states(n=500, frame_skip=4):
    """500 states from games played with RANDOM actions (fixed seeds), the same for everyone.
    The training log reports the average of max_a Q(s, a) over these states, as in the Nature
    paper: a smooth measure of what the network expects to earn."""
    key = (n, frame_skip)
    if key not in _FIXED:
        env, rng, states = make_env(frame_skip=frame_skip), np.random.default_rng(580), []
        obs, _ = env.reset(seed=580)
        t = 0
        while len(states) < n:
            obs, r, term, trunc, _ = env.step(int(rng.integers(N_ACTIONS)))
            t += 1
            if t % 10 == 0:
                states.append(obs)
            if term or trunc:
                obs, _ = env.reset()
        env.close()
        _FIXED[key] = np.stack(states)
    return _FIXED[key]


def mean_max_q(q_net, states, device):
    with torch.no_grad():
        return q_net(torch.as_tensor(states, device=device)).max(1)[0].mean().item()


# ------------------------------------------------------------------ checkpoints and logs
def _ckpts(run_dir):
    found = []
    for p in glob.glob(os.path.join(run_dir, "ckpt_*k.pt")):
        m = re.search(r"ckpt_(\d+)k\.pt$", p)
        if m:
            found.append((int(m.group(1)) * 1000, p))
    return sorted(found)


def load_q(path, device=None, core=None):
    """Load the Q-network saved in a checkpoint (or in a file with only its weights)."""
    if core is None:
        import dqn_core as core
    device = device or default_device()
    ck = torch.load(path, map_location=device)
    q = core.DQN(N_ACTIONS).to(device)
    q.load_state_dict(ck["q"] if "q" in ck else ck)
    q.eval()
    return q


def load_log(run_dir):
    with open(os.path.join(run_dir, "log.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ training
def train(run_dir, until_step, config=None, init_checkpoint=None, seed=0, core=None,
          loss_fn=None, device=None):
    """Train DQN until the global step `until_step`, saving everything in `run_dir`.

    Where it starts:
      - if run_dir already has checkpoints, from the LATEST one (so after a Colab disconnect,
        just run the same cell again: at most 50,000 steps are lost);
      - otherwise from `init_checkpoint` (e.g. "pong_dqn_300k.pt"), or from random weights.
    The replay buffer is NOT saved (it would take 5.6 GB): after every (re)start the agent first
    collects `learning_starts` new transitions, then learning continues.

    Every `eval_every` steps it plays `eval_games` evaluation games, prints one line, and saves
    a checkpoint (ckpt_XXXXk.pt: both networks, the optimizer and the step) and log.json.
    `loss_fn` replaces core.dqn_loss (same arguments), e.g. for Double DQN in Part 3."""
    if core is None:
        import dqn_core as core
    cfg = dict(CONFIG, **(config or {}))
    loss_fn = loss_fn or core.dqn_loss
    device = device or default_device()
    os.makedirs(run_dir, exist_ok=True)

    # the settings of a run directory must not change between sessions
    cfg_file = os.path.join(run_dir, "config.json")
    run_info = dict(cfg, seed=seed, init_checkpoint=init_checkpoint)
    if os.path.exists(cfg_file):
        with open(cfg_file) as f:
            old = json.load(f)
        diff = {k: (old.get(k), v) for k, v in run_info.items() if old.get(k) != v}
        if diff:
            raise ValueError(f"{run_dir} was started with other settings {diff}: use a new run_dir")
    else:
        with open(cfg_file, "w") as f:
            json.dump(run_info, f, indent=1)

    q_net, target_net = core.DQN(N_ACTIONS).to(device), core.DQN(N_ACTIONS).to(device)
    optimizer = torch.optim.Adam(q_net.parameters(), lr=cfg["lr"])
    log = dict(evals=[], episodes=[], sessions=[])
    found = _ckpts(run_dir)
    if found:
        start, path = found[-1]
        source = path
        log = load_log(run_dir)
        log["evals"] = [e for e in log["evals"] if e["step"] <= start]
        log["episodes"] = [e for e in log["episodes"] if e[0] <= start]
    elif init_checkpoint:
        path, source = init_checkpoint, init_checkpoint
    else:
        path, source, start = None, "random weights", 0
    if path:
        ck = torch.load(path, map_location=device)
        q_net.load_state_dict(ck["q"]); target_net.load_state_dict(ck["target"])
        optimizer.load_state_dict(ck["opt"]); start = ck["step"]
    else:
        target_net.load_state_dict(q_net.state_dict())
    if start >= until_step:
        print(f"{run_dir}: already at step {start:,} (>= {until_step:,}); nothing to do.")
        return log

    torch.manual_seed(seed * 1000 + start // 1000)
    rng = np.random.default_rng([seed, start])
    env = make_env(frame_skip=cfg["frame_skip"])
    obs, _ = env.reset(seed=seed * 1000 + start // 1000)
    buffer = core.ReplayBuffer(cfg["buffer_size"])
    states_q = fixed_states(frame_skip=cfg["frame_skip"])
    print(f"{run_dir}: from step {start:,} ({source}) to {until_step:,} on {device}; "
          f"the first {cfg['learning_starts']:,} steps only fill the replay buffer.", flush=True)

    def save_and_log(step, eps, losses, t_session):
        ev = evaluate(q_net, cfg["eval_games"], 10_000 + step, cfg["eval_eps"], cfg["frame_skip"], core)
        recent = [e[1] for e in log["episodes"][-20:]]
        log["evals"].append(dict(step=step, eps=eps, **ev,
                                 mean_max_q=mean_max_q(q_net, states_q, device),
                                 train_recent=float(np.mean(recent)) if recent else None,
                                 loss=float(np.mean(losses[-2000:])) if losses else None))
        sess = dict(start=start, end=step, seconds=time.time() - t_session, device=str(device))
        log["sessions"] = [x for x in log["sessions"] if x["start"] != start] + [sess]
        with open(os.path.join(run_dir, "log.json.tmp"), "w") as f:
            json.dump(log, f)
        os.replace(os.path.join(run_dir, "log.json.tmp"), os.path.join(run_dir, "log.json"))
        # the log first, then the checkpoint: resuming from the last checkpoint is always consistent
        ck = dict(q=q_net.state_dict(), target=target_net.state_dict(),
                  opt=optimizer.state_dict(), step=step)
        path = os.path.join(run_dir, f"ckpt_{step // 1000:04d}k.pt")
        torch.save(ck, path + ".tmp")                  # write, then rename: a disconnect
        os.replace(path + ".tmp", path)                # never leaves a broken checkpoint
        for s, p in _ckpts(run_dir):               # keep every 100k, and the latest
            if s < step and s % 100_000 != 0:
                os.remove(p)
        e = log["evals"][-1]
        tr = "   -  " if e["train_recent"] is None else f"{e['train_recent']:6.1f}"
        print(f"step {step:>9,}  eps {eps:.3f}  train(last 20) {tr}  "
              f"eval {np.mean(ev['scores']):+5.1f} {[int(s) for s in ev['scores']]}  "
              f"hits {ev['hits']}  meanQ {e['mean_max_q']:+.3f}  "
              f"[{(step - start) / (time.time() - t_session):.0f} steps/s]", flush=True)

    t0, losses, ep_ret = time.time(), [], 0.0
    if not log["evals"]:                           # the starting point of the curves
        save_and_log(start, core.epsilon_by_step(start, cfg["eps_start"], cfg["eps_end"],
                                                 cfg["eps_decay_steps"]), losses, t0)
    for step in range(start + 1, until_step + 1):
        eps = core.epsilon_by_step(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])
        action = core.select_action(q_net, obs, eps, N_ACTIONS, rng, device)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        # store `terminated` as done, NOT truncated: a game cut off by the time limit did not
        # really end, so its last state still has a future value
        buffer.push(obs, action, reward, next_obs, terminated)
        obs, ep_ret = next_obs, ep_ret + reward
        if terminated or truncated:
            log["episodes"].append([step, ep_ret, eps])
            obs, ep_ret = env.reset()[0], 0.0

        if step > start + cfg["learning_starts"] and step % cfg["train_freq"] == 0:
            s, a, r, s2, d = buffer.sample(cfg["batch_size"], rng)
            loss = loss_fn(q_net, target_net,
                           torch.as_tensor(s, device=device), torch.as_tensor(a, device=device),
                           torch.as_tensor(r, device=device), torch.as_tensor(s2, device=device),
                           torch.as_tensor(d, device=device), cfg["gamma"])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q_net.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            losses.append(loss.item())
        if step % cfg["target_sync"] == 0:
            target_net.load_state_dict(q_net.state_dict())
        if step % cfg["eval_every"] == 0 or step == until_step:
            save_and_log(step, eps, losses, t0)
    env.close()
    return log


# ------------------------------------------------------------------ question 5
def td_exercise(student_id, checkpoint="pong_dqn_300k.pt", core=None):
    """Plays one game with the 300k checkpoint (epsilon = 0.05, seeded by your student ID, on the
    CPU) and picks three transitions of it: one with reward 0, one with reward -1 or +1 that is
    NOT the end of the game, and the last one (done = 1). Which ones depends on your ID: the first
    reward-0 transition after step 50 + ID % 200, and point number 1 + ID % 10 of the game.
    Returns them with q_net's Q(s, .) and target_net's Q(s', .)."""
    if core is None:
        import dqn_core as core
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    ck = torch.load(checkpoint, map_location=dev)
    q, tgt = core.DQN(N_ACTIONS), core.DQN(N_ACTIONS)
    q.load_state_dict(ck["q"]); tgt.load_state_dict(ck["target"]); q.eval(); tgt.eval()
    sid = int(student_id)
    env, rng = make_env(), np.random.default_rng(sid)
    skip = 50 + sid % 200                          # where to look for the reward-0 transition
    nth_point = sid % 10                           # which point (0 = the first one of the game)
    picked, game = {}, 0
    while len(picked) < 3:                         # one game is almost always enough
        obs, _ = env.reset(seed=sid % 100_000 + game)
        t, done, points = 0, False, 0
        while not done:
            a = core.select_action(q, obs, 0.05, N_ACTIONS, rng, dev)
            nxt, r, term, trunc, _ = env.step(a)
            t, done = t + 1, term or trunc
            if term:
                kind = "end"
            elif r == 0:
                kind = "zero" if t > skip else None
            else:
                kind = "point" if points == nth_point else None
                points += 1
            if kind and kind not in picked:
                picked[kind] = (obs, a, r, nxt, float(term), t)
            obs = nxt
        game += 1
    env.close()
    rows = []
    for kind in ["zero", "point", "end"]:
        s, a, r, s2, d, t = picked[kind]
        with torch.no_grad():
            qs = q(torch.as_tensor(s).unsqueeze(0))[0].numpy()
            qt = tgt(torch.as_tensor(s2).unsqueeze(0))[0].numpy()
        rows.append(dict(kind=kind, step=t, action=int(a), reward=float(r), done=d,
                         q_s=qs, q_target_next=qt, state=s, next_state=s2))
    return rows


# ------------------------------------------------------------------ plots, tables, video
def plot_runs(runs, history="pong_dqn_300k_log.json", title=None, smooth=20):
    """runs: {label: run_dir or log dict}. Three panels against steps: score (evaluation mean,
    with the min-max of the games shaded, and the training average of `smooth` games dotted),
    your paddle hits per evaluation game, and the mean max Q on the fixed states.
    `history`: the log of the first 300k steps of the provided checkpoint (grey), or None."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    items = list(runs.items())
    if history and os.path.exists(history):
        with open(history) as f:
            items = [("provided checkpoint (0-300k)", json.load(f))] + items
    for label, run in items:
        L = run if isinstance(run, dict) else load_log(run)
        E = L["evals"]
        st = np.array([e["step"] for e in E]) / 1e3
        sc = np.array([np.mean(e["scores"]) for e in E])
        kw = dict(color="grey", ls="--") if label.startswith("provided") else dict(ls="-")
        line, = ax[0].plot(st, sc, marker="o", ms=3, label=label, **kw)
        c = line.get_color()
        ax[0].fill_between(st, [min(e["scores"]) for e in E], [max(e["scores"]) for e in E],
                           color=c, alpha=.12)
        ep = np.array([e[:2] for e in L["episodes"]], dtype=float)
        if len(ep) >= smooth:
            ax[0].plot(ep[smooth - 1:, 0] / 1e3, np.convolve(ep[:, 1], np.ones(smooth) / smooth, "valid"),
                       color=c, lw=.8, ls=":")
        ax[1].plot(st, [np.mean(e["hits"]) for e in E], "o-", ms=3, color=c, label=label)
        ax[2].plot(st, [e["mean_max_q"] for e in E], "o-", ms=3, color=c, label=label)
    ax[0].set_ylim(-22, 22); ax[0].axhline(0, color="k", lw=.5)
    ax[0].set_title("Score (evaluation mean, min-max shaded; training avg dotted)")
    ax[1].set_title("Your paddle hits per evaluation game (mean)")
    ax[2].set_title("Mean max Q on the fixed states")
    for a in ax:
        a.set_xlabel("steps (thousands; 1 step = 4 frames)"); a.grid(alpha=.3); a.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def summary_table(run, every=50_000):
    """One row per evaluation: step, score mean [min, max], your hits, the computer's hits,
    game length, training average of the last 20 games, mean max Q, loss."""
    L = run if isinstance(run, dict) else load_log(run)
    print(f"{'step':>9}  {'score':>6}  {'min':>4} {'max':>4}  {'hits':>6}  {'opp':>6}  "
          f"{'steps/game':>10}  {'train20':>7}  {'meanQ':>7}  {'loss':>7}")
    for e in L["evals"]:
        if e["step"] % every:
            continue
        tr = "      -" if e["train_recent"] is None else f"{e['train_recent']:7.1f}"
        ls = "      -" if e["loss"] is None else f"{e['loss']:7.4f}"
        print(f"{e['step']:>9,}  {np.mean(e['scores']):+6.1f}  {min(e['scores']):+4.0f} {max(e['scores']):+4.0f}  "
              f"{np.mean(e['hits']):6.1f}  {np.mean(e['opp_hits']):6.1f}  {np.mean(e['lens']):10.0f}  "
              f"{tr}  {e['mean_max_q']:+7.3f}  {ls}")
    secs = sum(s["seconds"] for s in L.get("sessions", []))
    if secs:
        steps = sum(s["end"] - s["start"] for s in L["sessions"])
        print(f"training time: {secs / 60:.1f} min for {steps:,} steps in {len(L['sessions'])} "
              f"session(s) ({steps / secs:.0f} steps/s, evaluations included)")


def compare_runs(runs, steps=(300_000, 400_000, 500_000, 600_000), level=10.0):
    """runs: {label: run_dir or log dict}. For each run: the mean evaluation score and the mean
    max Q at the given steps, the first step whose mean score is >= level, and the training
    speed (steps/s, evaluations included)."""
    head = "".join(f"{s // 1000:>8}k" for s in steps)
    print(f"{'run':<28}{head}   first >= {level:g}   meanQ at {steps[-1] // 1000}k   steps/s")
    for label, run in runs.items():
        L = run if isinstance(run, dict) else load_log(run)
        by = {e["step"]: e for e in L["evals"]}
        cells = "".join(f"{np.mean(by[s]['scores']):+9.1f}" if s in by else f"{'-':>9}" for s in steps)
        first = first_step_reaching(L, level)
        last = by.get(steps[-1])
        secs = sum(x["seconds"] for x in L.get("sessions", []))
        n = sum(x["end"] - x["start"] for x in L.get("sessions", []))
        first_s = "-" if first is None else f"{first:,}"
        q_s = "-" if last is None else f"{last['mean_max_q']:+.3f}"
        speed = f"{n / secs:7.0f}" if secs else "      -"
        print(f"{label:<28}{cells}   {first_s:>11}   {q_s:>12}   {speed}")


def first_step_reaching(run, level=10.0):
    """The first evaluation step whose mean score is >= level, or None."""
    L = run if isinstance(run, dict) else load_log(run)
    return next((e["step"] for e in L["evals"] if np.mean(e["scores"]) >= level), None)


def record_video(q_net, path, seed=2027, eps=0.05, fps=15, core=None):
    """Play one game (as evaluate() does) and save it as a video: an .mp4 (needs imageio-ffmpeg)
    or, if that fails, a .gif. Returns (the file written, the score, your hits)."""
    import imageio
    frames = []
    ev = evaluate(q_net, 1, seed, eps, core=core, frames=frames)
    try:
        imageio.mimsave(path, frames, fps=fps, macro_block_size=1)
    except Exception as err:                       # no ffmpeg: fall back to a GIF
        path = os.path.splitext(path)[0] + ".gif"
        print("mp4 failed (", err, "); writing", path)
        imageio.mimsave(path, frames[::2], duration=2 / fps)
    return path, ev["scores"][0], ev["hits"][0]
