"""Shared code for the MountainCar energy-control project (Team 7).

Everything the notebooks need lives here, so that every experiment uses exactly
the same environment, discretisation, agent, training loop and evaluation.

- make_env          : MountainCar-v0, optionally with a weaker engine (drift) or another step limit
- Discretizer       : turns the continuous state (position, velocity) into a grid cell
- QAgent            : tabular Q-learning agent; the Q-table is a PyTorch tensor
- train_q_learning  : training loop with epsilon-greedy exploration and an optional reward function
- evaluate          : runs a policy without exploration and returns success rate, steps and energy
- baseline policies : random, always-push-right, and a hand-written "push with the velocity" rule
"""
import os
import time
import random

import numpy as np
import pandas as pd
import torch
import gymnasium as gym

ENV_ID = "MountainCar-v0"
ACTION_NAMES = {0: "push left", 1: "no push", 2: "push right"}
DEFAULT_FORCE = 0.001          # engine force of the original environment
GOAL_POSITION = 0.5            # the flag on the right hill
TRAIN_SEED = 1_000_000         # start states used during training (1,000,000 and up)
VAL_SEED = 5_000               # start states for choosing checkpoints (validation)
TEST_SEED = 10_000             # start states for the final, one-time test
POS_RANGE = (-1.2, 0.6)
VEL_RANGE = (-0.07, 0.07)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(_ROOT, "results", "figures")
TAB_DIR = os.path.join(_ROOT, "results", "tables")
MODEL_DIR = os.path.join(_ROOT, "results", "models")


# --------------------------------------------------------------------------- environment
DEFAULT_GRAVITY = 0.0025       # slope pull of the original environment


def make_env(force=DEFAULT_FORCE, max_steps=200, load=1.0):
    """MountainCar-v0.

    load > 1 makes the slopes pull harder (gravity x load): the same machine now moves a heavier
    payload. We use it to simulate drift in production (notebook 05).
    """
    env = gym.make(ENV_ID, max_episode_steps=max_steps)
    env.unwrapped.force = force
    env.unwrapped.gravity = DEFAULT_GRAVITY * load
    return env


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- state discretisation
class Discretizer:
    """Cuts position and velocity into `bins` equal intervals each -> a bins x bins grid."""

    def __init__(self, bins=20):
        self.bins = bins
        self.low = np.array([POS_RANGE[0], VEL_RANGE[0]])
        self.high = np.array([POS_RANGE[1], VEL_RANGE[1]])

    def __call__(self, obs):
        idx = ((np.asarray(obs) - self.low) / (self.high - self.low) * self.bins).astype(int)
        idx = np.clip(idx, 0, self.bins - 1)
        return int(idx[0]), int(idx[1])


# --------------------------------------------------------------------------- agent
class QAgent:
    """Tabular Q-learning agent.

    The Q-table is a PyTorch tensor of shape (bins, bins, 3): one value per grid cell and action.
    For speed, the training loop reads and writes it through a NumPy view that shares the same
    memory (`self.q_np`), so every update changes the PyTorch tensor directly.
    """

    def __init__(self, bins=20, n_actions=3, init_value=0.0):
        self.disc = Discretizer(bins)
        self.q = torch.full((bins, bins, n_actions), float(init_value))
        self.q_np = self.q.numpy()          # shared memory with self.q
        self.n_actions = n_actions

    def greedy(self, obs):
        return int(self.q_np[self.disc(obs)].argmax())

    def act(self, obs, epsilon, rng):
        if rng.random() < epsilon:
            return int(rng.integers(self.n_actions))
        return self.greedy(obs)

    # policy interface used by `evaluate`
    def __call__(self, obs):
        return self.greedy(obs)

    def save(self, path):
        torch.save({"q": self.q, "bins": self.disc.bins}, path)

    @classmethod
    def load(cls, path):
        data = torch.load(path)
        agent = cls(bins=data["bins"])
        agent.q.copy_(data["q"])
        return agent


def epsilon_schedule(episode, n_episodes, start=1.0, end=0.01, decay_fraction=0.8):
    """Linear decay from `start` to `end` over the first `decay_fraction` of training."""
    frac = min(1.0, episode / max(1, decay_fraction * n_episodes))
    return start + frac * (end - start)


def is_push(action):
    return action != 1


# --------------------------------------------------------------------------- training
def train_q_learning(n_episodes=5000, bins=20, alpha=0.1, gamma=0.99,
                     eps_start=1.0, eps_end=0.01, decay_fraction=0.8,
                     seed=0, force=DEFAULT_FORCE, load=1.0, reward_fn=None, agent=None,
                     max_steps=200, verbose=False, checkpoint_every=None, val_episodes=100,
                     snapshot_at=()):
    """Train a tabular Q-learning agent.

    reward_fn(obs, action, next_obs, env_reward, terminated) -> reward used for LEARNING.
    The returned log always also contains the ORIGINAL environment reward, the number of steps,
    whether the goal was reached and how many pushes (energy) were used.
    Passing an existing `agent` continues training it (used for retraining after drift).

    checkpoint_every: if set, the greedy policy is evaluated every N episodes on VALIDATION start
    states (seeds 5,000+, never used for training or testing). The best Q-table is restored at the
    end - the RL version of early stopping with restore_best_weights.

    snapshot_at: episodes after which a copy of the state values V(s) = max_a Q(s, a) is stored
    (used to show how the delayed reward spreads backwards from the goal).
    The log also counts `wall_hits`: how often the car crashed into the left wall while learning
    (our measure of unsafe exploration).
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    env = make_env(force=force, max_steps=max_steps, load=load)
    if agent is None:
        agent = QAgent(bins=bins)
    q = agent.q_np
    disc = agent.disc
    rows, checkpoints, best, snapshots = [], [], None, {}
    t0 = time.time()
    for ep in range(n_episodes):
        eps = epsilon_schedule(ep, n_episodes, eps_start, eps_end, decay_fraction)
        obs, _ = env.reset(seed=TRAIN_SEED + seed * 100_000 + ep)   # never overlaps val/test
        s = disc(obs)
        env_return, learn_return, pushes, steps, wall_hits = 0.0, 0.0, 0, 0, 0
        terminated = truncated = False
        max_pos = obs[0]
        while not (terminated or truncated):
            a = agent.act(obs, eps, rng)
            nobs, r, terminated, truncated, _ = env.step(a)
            if nobs[0] <= POS_RANGE[0] + 1e-6 and obs[1] < 0:
                wall_hits += 1
            r_learn = r if reward_fn is None else reward_fn(obs, a, nobs, r, terminated)
            s2 = disc(nobs)
            target = r_learn if terminated else r_learn + gamma * q[s2].max()
            q[s + (a,)] += alpha * (target - q[s + (a,)])
            obs, s = nobs, s2
            env_return += r
            learn_return += r_learn
            pushes += is_push(a)
            steps += 1
            max_pos = max(max_pos, obs[0])
        rows.append({"episode": ep, "epsilon": eps, "env_return": env_return,
                     "learn_return": learn_return, "steps": steps,
                     "success": bool(terminated), "pushes": pushes, "wall_hits": wall_hits,
                     "max_position": max_pos})
        if (ep + 1) in snapshot_at:
            snapshots[ep + 1] = q.max(axis=2).copy()
        if checkpoint_every and (ep + 1) % checkpoint_every == 0:
            v = evaluate(agent, val_episodes, seed=VAL_SEED, force=force, max_steps=max_steps, load=load)
            score = (v["success_rate"], -v["mean_steps_all"])
            checkpoints.append({"episode": ep + 1, "val_success": v["success_rate"],
                                "val_steps": v["mean_steps_all"]})
            if best is None or score > best[0]:
                best = (score, agent.q.clone(), ep + 1)
        if verbose and (ep + 1) % 1000 == 0:
            recent = pd.DataFrame(rows[-1000:])
            print(f"episode {ep + 1:5d}  eps {eps:.2f}  success {recent.success.mean():5.1%}  "
                  f"mean steps {recent.steps.mean():6.1f}")
    env.close()
    log = pd.DataFrame(rows)
    log.attrs["train_seconds"] = time.time() - t0
    log.attrs["checkpoints"] = pd.DataFrame(checkpoints)
    log.attrs["snapshots"] = snapshots
    if best is not None:
        agent.q.copy_(best[1])                # restore the best validation checkpoint
        log.attrs["best_episode"] = best[2]
    return agent, log


# --------------------------------------------------------------------------- evaluation
def run_episode(policy, env, seed, record=False, fallback=None, fallback_after=None):
    """One episode with a fixed policy (no exploration).

    fallback / fallback_after: a safety controller that takes over if the goal has not been
    reached after `fallback_after` steps (human override / safe-mode rule).
    """
    obs, _ = env.reset(seed=seed)
    terminated = truncated = False
    steps, pushes, took_over = 0, 0, False
    traj = [obs.copy()] if record else None
    actions = [] if record else None
    while not (terminated or truncated):
        if fallback is not None and fallback_after is not None and steps >= fallback_after:
            took_over = True
            a = fallback(obs)
        else:
            a = policy(obs)
        obs, r, terminated, truncated, _ = env.step(a)
        steps += 1
        pushes += is_push(a)
        if record:
            traj.append(obs.copy())
            actions.append(a)
    out = {"success": bool(terminated), "steps": steps, "pushes": pushes, "fallback_used": took_over}
    if record:
        out["trajectory"] = np.array(traj)
        out["actions"] = np.array(actions)
    return out


def evaluate(policy, n_episodes=500, seed=TEST_SEED, force=DEFAULT_FORCE, max_steps=200,
             fallback=None, fallback_after=None, load=1.0):
    """Greedy evaluation on fixed, unseen start states (seeds 10,000+ are never used in training)."""
    env = make_env(force=force, max_steps=max_steps, load=load)
    res = [run_episode(policy, env, seed + i, fallback=fallback, fallback_after=fallback_after)
           for i in range(n_episodes)]
    env.close()
    df = pd.DataFrame(res)
    ok = df[df.success]
    return {"success_rate": df.success.mean(),
            "mean_steps_success": ok.steps.mean() if len(ok) else np.nan,
            "mean_steps_all": df.steps.mean(),
            "mean_pushes_success": ok.pushes.mean() if len(ok) else np.nan,
            "fallback_rate": df.fallback_used.mean()}


# --------------------------------------------------------------------------- baselines
def random_policy_factory(seed=0):
    rng = np.random.default_rng(seed)
    return lambda obs: int(rng.integers(3))


def always_right_policy(obs):
    return 2


def velocity_rule_policy(obs):
    """Hand-written expert rule: always push in the direction the car is already moving."""
    return 2 if obs[1] >= 0 else 0


# --------------------------------------------------------------------------- helpers
def smooth(x, window=100):
    return pd.Series(x).rolling(window, min_periods=1).mean().values


def greedy_action_grid(agent):
    """Greedy action per grid cell; cells never updated (all Q equal to init) are marked -1."""
    q = agent.q_np
    act = q.argmax(axis=2).astype(float)
    unvisited = np.all(q == q[..., :1], axis=2)
    act[unvisited] = -1
    return act


def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")


def savetable(df, name, index=False):
    os.makedirs(TAB_DIR, exist_ok=True)
    df.to_csv(os.path.join(TAB_DIR, name), index=index)
