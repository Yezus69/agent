import torch

from couch.learn.vtrace import critic_loss
from couch.student.heads import twohot_decode


def returns(reward, continuation, value, gamma, lam):
    discount = gamma * continuation.float()
    target, out = value[:, -1], []
    for k in reversed(range(reward.shape[1])):
        target = reward[:, k] + discount[:, k] * ((1 - lam) * value[:, k + 1] + lam * target)
        out.append(target)
    weight = torch.cat([torch.ones_like(discount[:, :1]), discount[:, :-1]], 1).cumprod(1)
    return torch.stack(out[::-1], 1), weight


@torch.no_grad()
def rollout(st, hz, memory, plan, goal, flags, pause, horizon, completion):
    states, actions, rewards, continuations = [hz], [], [], []
    for _ in range(horizon):
        aux = st.aux(hz)
        ag = torch.cat([aux, goal], -1)
        done = st.d_goal(ag).squeeze(-1).float().sigmoid()
        rewards.append(twohot_decode(st.r_l(ag)) + completion * done)
        continuations.append(st.c_phys(aux).squeeze(-1).float().sigmoid() * (1 - done))
        logits = st.actor(torch.cat([hz, memory, plan, goal, flags], -1))
        action = st.sample(logits, pause_mask=pause)
        hz = torch.cat(st.rssm.imagine(hz[:, : st.d_h], hz[:, st.d_h :], action), -1)
        states.append(hz)
        actions.append(action)
    return tuple(torch.stack(xs, 1) for xs in (states, actions, rewards, continuations))


def imagine(trainer, d):
    st, lc, rw = trainer.student, trainer.lc, trainer.cfg["rewards"]
    T, valid = lc["T"], d["valid"][:, : lc["T"]].bool()
    if not valid.any():
        zero = d["hz"].new_zeros(())
        return dict(actor_im=zero, critic_im=zero)
    hz, memory, plan, goal, flags, pause = (
        d[k][:, :T][valid].detach() for k in ("hz", "s_prime", "p", "goal", "flags", "pause_mask")
    )
    gctx = st.goal(goal.float())
    states, actions, reward, cont = rollout(
        st, hz, memory, plan, gctx.detach(), flags.float(), pause, trainer.H_eff, rw["completion"]
    )
    n = states.shape[1]

    def expand(x):
        return x[:, None].expand(-1, n, -1)

    u = torch.cat([states, expand(memory)], -1)
    pi, v1, v2 = st.policy(u, expand(plan), expand(gctx), expand(flags))
    with torch.no_grad():
        x = torch.cat([u, expand(plan), expand(gctx), expand(flags)], -1)
        ve1, ve2 = twohot_decode(trainer.v1_ema(x)), twohot_decode(trainer.v2_ema(x))
        target, weight = returns(reward, cont, torch.minimum(ve1, ve2), trainer.gamma, trainer.lam)
        advantage = (target - (twohot_decode(v1[:, :-1]) + twohot_decode(v2[:, :-1])) / 2) / max(1.0, trainer.S)
    logits, mask = [x[:, :-1] for x in pi], expand(pause)[:, :-1]
    lp, entropy = st.logprob(logits, actions, mask).sum(-1), st.entropy(logits, mask).sum(-1)
    actor = -(weight * (lp * advantage + lc["entropy"] * entropy)).mean()
    critic = critic_loss(
        v1[:, :-1],
        v2[:, :-1],
        target,
        ve1[:, :-1],
        ve2[:, :-1],
        torch.ones_like(weight),
        weight * d["critic_weight"][:, :T][valid, None],
    )
    return dict(actor_im=trainer.w_im * actor, critic_im=trainer.w_im * critic)
