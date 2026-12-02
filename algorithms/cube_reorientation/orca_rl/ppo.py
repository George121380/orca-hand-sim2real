"""Asymmetric PPO (actor on deployable observations, critic on privileged state), GPU rollouts.

Ported from ~/projects/orca-continuous-spin/scripts/train.py and extended with observation
normalization, adaptive learning rate (KL target) and time-limit bootstrapping.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=5.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim)); self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.tensor(1e-4)); self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x[torch.isfinite(x).all(-1)]
        if x.shape[0] < 2:
            return
        b_mean, b_var, b_n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        d = b_mean - self.mean; tot = self.count + b_n
        self.mean += d * b_n / tot
        self.var = (self.var * self.count + b_var * b_n + d.square() * self.count * b_n / tot) / tot
        self.count = tot

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-6)).clamp(-self.clip, self.clip)


def mlp(d, out, hidden=(512, 256, 128)):
    layers, last = [], d
    for h in hidden:
        layers += [nn.Linear(last, h), nn.ELU()]; last = h
    layers.append(nn.Linear(last, out))
    return nn.Sequential(*layers)


class Agent(nn.Module):
    def __init__(self, actor_dim, critic_dim, action_dim, init_logstd=-1.0, max_logstd=0.5):
        super().__init__()
        self.actor_norm, self.critic_norm = RunningNorm(actor_dim), RunningNorm(critic_dim)
        self.actor = mlp(actor_dim, action_dim); self.critic = mlp(critic_dim, 1)
        self.logstd = nn.Parameter(torch.full((action_dim,), init_logstd))
        self.max_logstd = max_logstd
        nn.init.uniform_(self.actor[-1].weight, -1e-3, 1e-3); nn.init.zeros_(self.actor[-1].bias)

    def dist(self, obs):
        return Normal(self.actor(self.actor_norm(obs)), self.logstd.clamp(-2.5, self.max_logstd).exp())

    def act_deterministic(self, obs):
        return self.actor(self.actor_norm(obs))

    def value(self, critic_obs):
        return self.critic(self.critic_norm(critic_obs)).squeeze(-1)


class PPO:
    def __init__(self, agent: Agent, lr=3e-4, gamma=.99, lam=.95, clip=.2, epochs=5, minibatches=4,
                 entropy=.003, value_coef=1.0, kl_target=.016, max_grad=1.0):
        self.agent = agent
        self.opt = torch.optim.Adam(agent.parameters(), lr=lr, eps=1e-5)
        self.lr, self.gamma, self.lam, self.clip = lr, gamma, lam, clip
        self.epochs, self.mb, self.entropy, self.vc, self.kl_target, self.max_grad = epochs, minibatches, entropy, value_coef, kl_target, max_grad

    def update(self, S, last_value):
        T = S['reward'].shape[0]
        adv = torch.zeros_like(S['reward']); gae = torch.zeros_like(last_value); nv = last_value
        for t in reversed(range(T)):
            live = 1 - S['done'][t]
            td = S['reward'][t] + self.gamma * nv * live - S['value'][t]
            gae = td + self.gamma * self.lam * live * gae
            adv[t] = gae; nv = S['value'][t]
        ret = adv + S['value']
        flat = {k: v.flatten(0, 1) for k, v in S.items()}
        adv, ret = adv.flatten(), ret.flatten()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        B = adv.shape[0]
        stats = dict(kl=0., value_loss=0., policy_loss=0., lr=self.lr)
        for _ in range(self.epochs):
            kls = []
            for ids in torch.randperm(B, device=adv.device).chunk(self.mb):
                d = self.agent.dist(flat['obs'][ids])
                logp = d.log_prob(flat['action'][ids]).sum(-1)
                ratio = (logp - flat['logp'][ids]).exp()
                pobj = torch.minimum(ratio * adv[ids], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[ids])
                if 'mask' in flat:     # steps where the env overrode the action carry no policy gradient
                    mk = flat['mask'][ids]; pl = -(pobj * mk).sum() / mk.sum().clamp_min(1)
                else:
                    pl = -pobj.mean()
                v = self.agent.value(flat['critic'][ids])
                vl = .5 * (v - ret[ids]).square().mean()
                loss = pl + self.vc * vl - self.entropy * d.entropy().sum(-1).mean()
                self.opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(self.agent.parameters(), self.max_grad); self.opt.step()
                with torch.no_grad():
                    kls.append(float(((ratio - 1) - (logp - flat['logp'][ids])).mean()))
                stats.update(value_loss=float(vl.detach()), policy_loss=float(pl.detach()))
            kl = sum(kls) / len(kls)
            stats['kl'] = kl
            if kl > 2 * self.kl_target:
                self.lr = max(self.lr / 1.5, 3e-5)
            elif kl < self.kl_target / 2:
                self.lr = min(self.lr * 1.5, 1e-3)
            for g in self.opt.param_groups:
                g['lr'] = self.lr
            stats['lr'] = self.lr
            if kl > 4 * self.kl_target:
                break
        return stats
