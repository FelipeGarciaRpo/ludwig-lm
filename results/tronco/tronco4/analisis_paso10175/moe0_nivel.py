"""What the level of a sigmoid router does to its scores, its gap, its bias and its gates.

A model of one MoE layer's router with the spreads that MoE layer 0 of tronco4 logs in its eval rows, and
everything else as the repo does it: logits in FP32, scores = sigmoid(logits), the experts chosen by
top-k(scores + bias), the gates = the chosen scores normalised to sum 1 (times route_scale, left out here),
and the bias from the quantile rule (``bias_targets``, copied from ludwig_lm/afmoe.py at 8accc63).

    logit[t, i] = mu + a_t + o_i + sd_w * f_i * e_ti

mu: the level; a_t: what a token adds to all its experts (it gives the spread of lse between tokens);
o_i: the expert's offset (router_offset_std); e_ti: unit normal noise; f_i: how much wider or narrower than
the rest expert i spreads over the tokens (mean 1; all 1 in the first model). sd_w and the spread of a_t are
set so that the experts' mean spread over the tokens is router_specific_std and the variance of lse is z - lse².

It is a model: real logits are not independent normals. Part 1 says how far each one is from the log.

Usage: python moe0_nivel.py            (needs torch; ~1 min on a CPU)
"""
import io
import sys

import torch

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
E, K, N = 44, 4, 65536


def bias_targets(scores, bias, k: int):
    """Copied from ludwig_lm/afmoe.py (8accc63)."""
    tot = scores + bias
    top = torch.topk(tot, k + 1, dim=1).values
    inside = tot >= top[:, k - 1:k]
    beat = torch.where(inside, top[:, k:k + 1], top[:, k - 1:k])
    need = beat - scores
    kth = min(need.shape[0], max(1, round(need.shape[0] * k / need.shape[1])))
    return torch.sort(need, dim=0).values[kth - 1]


def noise(seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(N, E, generator=g, dtype=torch.float64), torch.randn(N, 1, generator=g, dtype=torch.float64),
            torch.randn(1, E, generator=g, dtype=torch.float64))


def widths(het, seed=7):
    """f_i: lognormal with spread `het`, mean 1 (het 0: every expert spreads alike)."""
    f = torch.exp(het * torch.randn(1, E, generator=torch.Generator().manual_seed(seed), dtype=torch.float64))
    return f / f.mean()


def logits64(mu, sd_w, sd_a, sd_o, parts, het=0.0):
    e, a, o = parts
    return mu + sd_a * a + sd_o * (o - o.mean()) / o.std() + sd_w * widths(het) * e


def fit(lse, var_lse, specific, sd_o, parts, het=0.0):
    """sd_a and mu that give the logged variance and mean of lse, with the experts' mean spread at `specific`."""
    def sd_w_for(sd_a):
        lo, hi = 0.0, specific
        for _ in range(40):
            w = (lo + hi) / 2
            got = (sd_a ** 2 + (w * widths(het)) ** 2).sqrt().mean().item()
            lo, hi = (w, hi) if got < specific else (lo, w)
        return w
    lo, hi = 0.0, specific * 0.999
    for _ in range(40):
        sd_a = (lo + hi) / 2
        v = torch.logsumexp(logits64(0.0, sd_w_for(sd_a), sd_a, sd_o, parts, het), -1).var().item()
        lo, hi = (sd_a, hi) if v < var_lse else (lo, sd_a)
    sd_w = sd_w_for(sd_a)
    mu = lse - torch.logsumexp(logits64(0.0, sd_w, sd_a, sd_o, parts, het), -1).mean().item()
    return mu, sd_w, sd_a


def measure(lg64, steps=400, sample=4096, seed=1):
    """The router's numbers for these logits, in FP32 as the repo computes them."""
    lg = lg64.float()
    s = torch.sigmoid(lg)
    top = torch.topk(s, K + 1, dim=-1)
    gap = top.values[:, K - 1] - top.values[:, K]
    b = torch.zeros(E)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):                               # the quantile rule, damp 0.5, re-centred
        idx = torch.randint(0, N, (sample,), generator=g)
        b = b + 0.5 * (bias_targets(s[idx], b, K) - b)
        b = b - b.mean()
    chosen = torch.topk(s + b, K, dim=1).indices
    own = top.indices[:, :K].sort(-1).values
    decides = (own != chosen.sort(-1).values).any(-1).float().mean().item()
    load = torch.bincount(chosen.reshape(-1), minlength=E).double()
    cs = s.gather(1, chosen).double()
    gates = cs / cs.sum(-1, keepdim=True) * K            # 1.0 each when they are equal
    rank = (s.unsqueeze(1) > s.gather(1, chosen).unsqueeze(2)).sum(-1)      # experts with a better score
    tot = torch.topk(s + b, K + 1, dim=1).values
    sm, bd = s.double().mean(0), b.double()
    corr = ((bd - bd.mean()) * (sm - sm.mean())).sum() / ((bd - bd.mean()).norm() * (sm - sm.mean()).norm())
    return {"lse": torch.logsumexp(lg64, -1).mean().item(), "s_mean": (s.double().mean(0).min().item(),
                                                                         s.double().mean(0).max().item()),
            "s_sd": (s.double().std(0).min().item(), s.double().std(0).max().item()), "corr": corr.item(),
            "gap": gap.median().item(), "range": (b.max() - b.min()).item(), "decides": decides,
            "load": (load.max() / load.mean()).item(), "gate_min": gates.min(-1).values.mean().item(),
            "gate_max": gates.max(-1).values.mean().item(), "rank_mean": rank.double().mean().item(),
            "outside_2k": (rank >= 2 * K).double().mean().item(),
            "tie_raw": (gap == 0).float().mean().item(), "tie_total": (tot[:, K - 1] == tot[:, K]).float().mean().item(),
            "one": (s.max(-1).values == 1.0).float().mean().item()}


# MoE layer 0 in the eval rows of results/tronco/tronco4/ (t4_moe0.py prints them): step, lse, z,
# router_specific_std, router_offset_std, router_margin, bias_range, bias_decides, score_mean_min and _max,
# score_sd_min and _max, bias_score_corr
LOGGED = [(2097, 1.491, 2.32, 0.739, 0.239, 0.009562, 0.18372, 0.839, 0.0502, 0.1338, 0.0231, 0.1100, -0.958),
          (4000, 1.599, 2.87, 1.273, 0.198, 0.012675, 0.32638, 0.800, 0.0518, 0.1700, 0.0351, 0.1960, -0.908),
          (5930, 2.483, 6.51, 1.398, 0.180, 0.021501, 0.53268, 0.815, 0.0998, 0.2627, 0.0730, 0.2893, -0.883),
          (7500, 3.493, 12.51, 1.414, 0.191, 0.022878, 0.50250, 0.833, 0.2148, 0.3704, 0.1354, 0.3116, -0.651),
          (8750, 4.349, 19.22, 1.424, 0.197, 0.017011, 0.35665, 0.841, 0.3719, 0.5371, 0.1821, 0.3182, -0.392),
          (10000, 5.020, 25.70, 1.476, 0.190, 0.011821, 0.25101, 0.834, 0.4873, 0.6285, 0.2095, 0.3231, -0.304)]
parts = noise(0)


def against_log(het):
    print(" step   lse | gap: log   model | range/gap: log model | decides: log model | mean score: log   model      "
          "| score sd: log     model      | corr: log model")
    for step, lse, z, spec, sd_o, gap, rng, dec, smin, smax, dmin, dmax, corr in LOGGED:
        mu, sd_w, sd_a = fit(lse, z - lse * lse, spec, sd_o, parts, het)
        m = measure(logits64(mu, sd_w, sd_a, sd_o, parts, het))
        print(f"{step:5d} {lse:5.2f} | {gap:8.5f} {m['gap']:8.5f} | {rng / gap:8.1f} {m['range'] / m['gap']:9.1f} | "
              f"{dec:8.2f} {m['decides']:6.2f} | {smin:.3f}-{smax:.3f} {m['s_mean'][0]:.3f}-{m['s_mean'][1]:.3f} | "
              f"{dmin:.3f}-{dmax:.3f} {m['s_sd'][0]:.3f}-{m['s_sd'][1]:.3f} | {corr:+.2f} {m['corr']:+.2f}   "
              f"(mu {mu:+.2f}, sd_w {sd_w:.2f}, sd_a {sd_a:.2f})")
    return mu, sd_w, sd_a, sd_o, lse


print("Part 1a. The model with every expert spreading alike, against the log (MoE layer 0 of tronco4)")
against_log(0.0)
# how unequal the experts' spreads must be for the bias to decide what it decides at step 10000 (0.834)
step, lse, z, spec, sd_o, gap, rng, dec = LOGGED[-1][:8]
lo, hi = 0.0, 0.6
for _ in range(9):
    HET = (lo + hi) / 2
    mu, sd_w, sd_a = fit(lse, z - lse * lse, spec, sd_o, parts, HET)
    got = measure(logits64(mu, sd_w, sd_a, sd_o, parts, HET))["decides"]
    lo, hi = (HET, hi) if got < dec else (lo, HET)
f = widths(HET)
print(f"\nPart 1b. The model with unequal spreads (het {HET:.3f}: the widest expert spreads {f.max().item():.2f}x the "
      f"mean, the narrowest {f.min().item():.2f}x), set so that the bias decides {dec:.0%} at step 10000")
mu0, sd_w, sd_a, sd_o, lse0 = against_log(HET)
print(f"\nPart 2. The layer of part 1b as at step 10000 (sd_w {sd_w:.2f}, sd_a {sd_a:.2f}, offsets {sd_o:.2f}) with "
      "the level raised")
print("  FP32: one step of a float just below 1.0 is 6.0e-08")
print("  lse  mean score      gap   in FP32 steps  bias range  range/gap decides busiest  gates min-max  "
      "chosen: mean rank, outside the 8 best | ties 4th=5th: scores, scores+bias | a score = 1.0")
for lse in (1.5, 2.5, 3.5, 5.02, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20):
    m = measure(logits64(mu0 + lse - lse0, sd_w, sd_a, sd_o, parts, HET))
    ratio = f"{m['range'] / m['gap']:.1f}" if m["gap"] > 0 else "-"          # a gap of 0: the median token ties
    print(f"{lse:5.2f}  {m['s_mean'][0]:.3f}-{m['s_mean'][1]:.3f}  {m['gap']:9.2e} {m['gap'] / 5.96e-8:11.0f}   "
          f"{m['range']:9.2e}  {ratio:>8}  {m['decides']:5.2f}  {m['load']:6.2f}   "
          f"{m['gate_min']:.3f}-{m['gate_max']:.3f}   {m['rank_mean']:5.2f}  {m['outside_2k']:5.1%}   | "
          f"{m['tie_raw']:6.1%} {m['tie_total']:6.1%} | {m['one']:6.1%}")
