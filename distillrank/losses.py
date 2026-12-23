"""The four training methods. Each takes one question's candidates.

s: student scores, t: saved teacher scores, y: labels. All are 1-D tensors.
The two GRPO methods differ only in who samples the rankings.
"""
import torch
import torch.nn.functional as F

K, GROUP, KL_WEIGHT, ENTROPY_WEIGHT = 6, 8, 1.0, 0.01


def rank_normalize(t):
    """Teacher scores to 0..1 by rank; tied scores share the average rank."""
    below = (t[None] < t[:, None]).sum(1).float()
    equal = (t[None] == t[:, None]).sum(1).float()
    return (below + (equal - 1) / 2) / max(1, len(t) - 1)


def sample_rankings(scores, n, k, gen):
    """Draw n top-k rankings, where high scores tend to come first.

    Adding Gumbel noise and sorting gives exact Plackett-Luce samples.
    """
    u = torch.rand(n, len(scores), generator=gen).clamp_(1e-10, 1 - 1e-7).to(scores.device)
    return (scores.detach() - torch.log(-torch.log(u))).topk(min(k, len(scores)), dim=1).indices


def ranking_logprob(s, rankings):
    """Log-probability the student gives to each sampled top-k ranking."""
    n, k = rankings.shape
    left = s.expand(n, -1)
    taken = torch.zeros(n, len(s), dtype=torch.bool, device=s.device)
    total = torch.zeros(n, device=s.device)
    for i in range(k):
        logp = F.log_softmax(left.masked_fill(taken, float("-inf")), dim=1)
        pick = rankings[:, i : i + 1]
        total = total + logp.gather(1, pick)[:, 0]
        taken = taken.scatter(1, pick, True)
    return total


def ndcg_reward(rankings, rel):
    gain = 2.0 ** rel - 1
    k = rankings.shape[1]
    discount = 1 / torch.log2(torch.arange(k, device=rel.device).float() + 2)
    ideal = (gain.sort(descending=True).values[:k] * discount).sum()
    return (gain[rankings] * discount).sum(1) / ideal.clamp_min(1e-12)


def grpo_from_rankings(s, t, rankings):
    reward = ndcg_reward(rankings, rank_normalize(t))
    advantage = (reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6)
    policy = -(advantage * ranking_logprob(s, rankings)).mean()
    logp = F.log_softmax(s, dim=0)
    p = logp.exp()
    kl = (p * (logp - F.softmax(t, dim=0).clamp_min(1e-12).log())).sum()
    entropy = -(p * logp).sum()
    loss = policy + KL_WEIGHT * kl - ENTROPY_WEIGHT * entropy
    return loss, {"reward": reward.mean().item(), "kl": kl.item(), "entropy": entropy.item()}


def on_policy_grpo(s, t, y, gen):
    return grpo_from_rankings(s, t, sample_rankings(s, GROUP, K, gen))


def off_policy_grpo(s, t, y, gen):
    return grpo_from_rankings(s, t, sample_rankings(t, GROUP, K, gen))


def offline_kd(s, t, y, gen):
    """Match the teacher's score distribution over the candidates."""
    loss = F.kl_div(F.log_softmax(s, 0), F.log_softmax(t, 0), log_target=True, reduction="sum")
    return loss, {}


def sft(s, t, y, gen):
    """Learn relevant or not from the labels. The teacher is not used."""
    return F.binary_cross_entropy_with_logits(s, (y > 0).float()), {}


METHODS = {"sft": sft, "offline_kd": offline_kd,
           "off_policy_grpo": off_policy_grpo, "on_policy_grpo": on_policy_grpo}
