"""Benchmarks / findings for ginient-lab. Run: python3 benchmarks/benchmark.py"""
import os
import random
import sys
import time
from collections import defaultdict
from fractions import Fraction
from math import log2, sqrt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ginient_lab.core import (
    analyze_3qubit, concurrence_generalized, entropy, entropy_compare,
    linear_entropy_norm, majorizes, monogamy_gap, ppt_bound, purity,
    rank_uniform, robin_hood, roof_from_concurrence, schmidt_sum,
    schmidt_sum_decimal, spectra, state_from_terms, uniformity_lambda,
    uniformity_p, uniformity_rank, vidal_probability,
)

F = Fraction


def table(title):
    print(f"\n== {title} ==")


def fmt(spec):
    return "(" + ", ".join(str(x) for x in spec) + ")"


def main():
    start = time.time()

    table("1. Variants on example spectra (U_p / U_rank exact, U_lam float)")
    examples = [
        (F(1), F(0), F(0), F(0)),
        (F(1, 2), F(1, 2), F(0), F(0)),
        (F(1, 2), F(1, 4), F(1, 4), F(0)),
        (F(1, 4), F(1, 4), F(1, 4), F(1, 4)),
        (F(3, 4), F(1, 12), F(1, 12), F(1, 12)),
        (F(1, 3), F(1, 3), F(1, 3), F(0)),
    ]
    for p in examples:
        print(f"{fmt(p):28s} U_p={uniformity_p(p)} U_rank={uniformity_rank(p)} "
              f"U_lam={uniformity_lambda(p):.6f} H={entropy(p):.6f} "
              f"S={schmidt_sum(p):.6f}")

    table("2. Flat rank-r spectrum in dimension d: U_p=(r-1)/(d-1) exactly")
    for d in (2, 3, 4, 6, 8):
        row = [str(uniformity_p(rank_uniform(d, r))) for r in range(1, d + 1)]
        print(f"d={d}: U_p by r=1..{d}: {row}  U_rank=1 for r>=2, "
              f"H=log2(r) independent of d")

    table("3. Padding / epsilon: U_rank is discontinuous, U_p is not")
    for k in range(1, 7):
        eps = F(1, 10 ** k)
        p = (F(1, 2) - eps / 2, F(1, 2) - eps / 2, eps)
        print(f"eps=1e-{k}: p=(1/2-eps/2, 1/2-eps/2, eps) "
              f"U_p={float(uniformity_p(p)):.6f} U_rank={float(uniformity_rank(p)):.6f}")
    print("eps=0 exactly: U_p=1/2 (d=3), U_rank=1 (rank 2) -- jump of 1/2")

    table("4. Census of rational spectra, denominator 12")
    for d in (2, 3, 4, 5, 6):
        sp = list(spectra(d, 12))
        uvals = defaultdict(list)
        pvals = defaultdict(list)
        for p in sp:
            uvals[uniformity_p(p)].append(p)
            pvals[purity(p)].append(p)
        print(f"d={d}: {len(sp)} spectra, {len(uvals)} distinct U_p "
              f"(max collision {max(len(v) for v in uvals.values())}), "
              f"{len(pvals)} distinct purities "
              f"(max collision {max(len(v) for v in pvals.values())})")

    table("5. Ordering discordance vs entropy / purity / Schmidt sum")
    print("denominator 12; entropy compared exactly, S in 60-digit Decimal")
    for d in (3, 4, 5):
        sp = list(spectra(d, 12))
        us = [uniformity_p(p) for p in sp]
        purs = [purity(p) for p in sp]
        ss = [schmidt_sum_decimal(p) for p in sp]
        counts = {"H": [0, 0], "purity": [0, 0], "S": [0, 0]}
        for i in range(len(sp)):
            for j in range(i + 1, len(sp)):
                du = (us[i] > us[j]) - (us[i] < us[j])
                if du == 0:
                    continue
                dh = entropy_compare(sp[i], sp[j])
                if dh != 0:
                    counts["H"][1] += 1
                    counts["H"][0] += du * dh < 0
                dp = (purs[j] > purs[i]) - (purs[j] < purs[i])  # less pure = more entangled
                if dp != 0:
                    counts["purity"][1] += 1
                    counts["purity"][0] += du * dp < 0
                diff_s = ss[i] - ss[j]
                ds = 0 if abs(diff_s) < __import__("decimal").Decimal("1e-40") else (1 if diff_s > 0 else -1)
                if ds != 0:
                    counts["S"][1] += 1
                    counts["S"][0] += du * ds < 0
        print(f"d={d}: " + ", ".join(
            f"{k} discordant {v[0]}/{v[1]} ({v[0] / v[1]:.3f})"
            for k, v in counts.items()))

    table("6. Same entropy / same U_p / same purity, different other measure")
    a = (F(1, 4), F(1, 4), F(1, 4), F(1, 4), F(0))
    b = (F(1, 2), F(1, 8), F(1, 8), F(1, 8), F(1, 8))
    print(f"H equal exactly (compare={entropy_compare(a, b)}): {fmt(a)} "
          f"U_p={uniformity_p(a)} vs {fmt(b)} U_p={uniformity_p(b)}, H=2 bits both")
    sp = list(spectra(4, 12))
    by_u = defaultdict(list)
    by_pur = defaultdict(list)
    for p in sp:
        by_u[uniformity_p(p)].append(p)
        by_pur[purity(p)].append(p)
    shown = 0
    for u, group in sorted(by_u.items()):
        if len(group) > 1 and shown < 3:
            print(f"same U_p={u}: " + "; ".join(
                f"{fmt(p)} H={entropy(p):.4f}" for p in group[:3]))
            shown += 1
    # denominator 12 is too coarse: same purity forces same U_p there;
    # denominator 20 separates them
    by_pur20 = defaultdict(list)
    for p in spectra(4, 20):
        by_pur20[purity(p)].append(p)
    shown = 0
    for pur, group in sorted(by_pur20.items()):
        if len({uniformity_p(p) for p in group}) > 1 and shown < 3:
            print(f"same purity={pur} (den=20): " + "; ".join(
                f"{fmt(p)} U_p={uniformity_p(p)}" for p in group[:3]))
            shown += 1

    table("7. Majorization census (d=4, denominator 12): LOCC monotonicity")
    sp = list(spectra(4, 12))
    comparable = incomparable = violations = 0
    for i, p in enumerate(sp):
        for q in sp[i + 1:]:
            if majorizes(p, q) or majorizes(q, p):
                comparable += 1
                # more concentrated spectrum must not have larger U_p
                conc, spread = (p, q) if majorizes(p, q) else (q, p)
                if uniformity_p(conc) > uniformity_p(spread):
                    violations += 1
            else:
                incomparable += 1
    print(f"{comparable} comparable pairs, {incomparable} incomparable, "
          f"U_p monotonicity violations={violations}")

    table("8. Robin Hood transfers and concavity (Jensen) census")
    rng = random.Random(20261222)
    bad_p = bad_lam = 0
    trials = 20000
    for _ in range(trials):
        d = rng.choice([3, 4, 5])
        x = [rng.expovariate(1.0) for _ in range(d)]
        tot = sum(x)
        p = tuple(F(v).limit_denominator(10 ** 6) for v in
                  [v / tot for v in x])
        p = tuple(sorted(p, reverse=True))
        # renormalize exactly after rounding
        p = p[:-1] + (1 - sum(p[:-1]),)
        if min(p) < 0:
            continue
        i, j = sorted(rng.sample(range(d), 2))
        if p[i] <= p[j]:
            continue
        delta = (p[i] - p[j]) / 4
        q = robin_hood(p, i, j, delta)
        if uniformity_p(q) < uniformity_p(p):
            bad_p += 1
        if uniformity_lambda(q) < uniformity_lambda(p) - 1e-12:
            bad_lam += 1
    print(f"{trials} seeded transfers: U_p decreased {bad_p} times, "
          f"U_lam decreased {bad_lam} times")
    sp = list(spectra(4, 12))
    strict = equal = viol = 0
    for i, p in enumerate(sp):
        for q in sp[i + 1:]:
            # both sorted descending: midpoint stays in the same Weyl
            # chamber, where U_p is exactly linear
            mid = tuple((a + b) / 2 for a, b in zip(p, q))
            lhs = uniformity_p(mid)
            rhs = (uniformity_p(p) + uniformity_p(q)) / 2
            if lhs > rhs:
                strict += 1
            elif lhs == rhs:
                equal += 1
            else:
                viol += 1
    print(f"Jensen midpoint census d=4 den=12 (both sorted): strict {strict}, "
          f"equal {equal}, violations {viol} (linear in the sorted chamber)")
    strict = equal = viol = 0
    for p in sp:
        q = tuple(reversed(p))  # same spectrum, opposite ordering
        mid = tuple((a + b) / 2 for a, b in zip(p, q))
        lhs = uniformity_p(mid)
        rhs = uniformity_p(p)
        if lhs > rhs:
            strict += 1
        elif lhs == rhs:
            equal += 1
        else:
            viol += 1
    print(f"midpoint with reversed ordering: strict {strict}, equal {equal}, "
          f"violations {viol} (concavity bites only across orderings)")

    table("9. Bounds: U_p <= PPT/realignment bound and <= linear entropy")
    for d in (3, 4, 5):
        sp = list(spectra(d, 12))
        max_ratio_ppt = max(float(uniformity_p(p)) / ppt_bound(p)
                            for p in sp if ppt_bound(p) > 1e-12)
        min_ratio_ppt = min(float(uniformity_p(p)) / ppt_bound(p)
                            for p in sp if ppt_bound(p) > 1e-12)
        viol_lin = sum(1 for p in sp
                       if uniformity_p(p) > linear_entropy_norm(p))
        eq_lin = sum(1 for p in sp
                     if uniformity_p(p) == linear_entropy_norm(p))
        print(f"d={d}: U_p/((S^2-1)/(d-1)) in [{min_ratio_ppt:.4f}, "
              f"{max_ratio_ppt:.4f}] (1 attained by flat spectra); "
              f"U_p > linear-entropy violations={viol_lin}, equalities={eq_lin}")
    print("so the PPT/realignment quantity bounds U_p from ABOVE in this "
          "normalization; no positive linear lower bound exists "
          "(d=2, p=(1-t,t): U_p/((S^2-1)) = sqrt(t/(1-t)) -> 0)")

    table("10. LOCC: deterministic Nielsen vs probabilistic Vidal")
    src = (F(9, 10), F(1, 10))
    for t in (F(1, 4), F(3, 8), F(1, 2)):
        tgt = (1 - t, t)
        print(f"{fmt(src)} U_p={uniformity_p(src)} -> {fmt(tgt)} "
              f"U_p={uniformity_p(tgt)}: deterministic={majorizes(tgt, src)}, "
              f"Vidal P={vidal_probability(src, tgt)}")
    src4 = (F(1, 2), F(1, 2), F(0), F(0))
    tgt4 = (F(1, 4), F(1, 4), F(1, 4), F(1, 4))
    print(f"{fmt(src4)} U_p={uniformity_p(src4)} -> uniform d=4 U_p=1: "
          f"Vidal P={vidal_probability(src4, tgt4)} (rank cannot grow)")

    table("11. Lambda variant: saturation and padding")
    for d in (4, 8, 16, 64):
        flat = rank_uniform(d, d)
        half = rank_uniform(d, d // 2)
        print(f"d={d}: uniform U_lam={uniformity_lambda(flat):.6f} "
              f"H={log2(d):.3f}; flat rank d/2: U_p={uniformity_p(half)} "
              f"U_lam={uniformity_lambda(half):.6f} U_rank={uniformity_rank(half)}")
    print(f"concurrence-type sqrt(2(1-purity)) at uniform d=64: "
          f"{concurrence_generalized(rank_uniform(64, 64)):.6f} (saturates sqrt(2))")

    table("12. Two-qubit convex roof U_roof = 1 - sqrt(1 - C^2)")
    for c in (0.0, 1 / 3, 0.5, 2 / 3, 0.9, 1.0):
        print(f"C={c:.4f}: U_roof={roof_from_concurrence(c):.6f}")
    print("W pair state: C=2/3, U_roof=1-sqrt(5)/3="
          f"{roof_from_concurrence(2 / 3):.6f}; explicit equal-concurrence "
          "decomposition (|00> +/- |01> +/- |10>)/sqrt(3) attains it")
    for eta in (F(1, 3), F(1, 2), F(2, 3), F(1)):
        c = max(0.0, (3 * float(eta) - 1) / 2)
        print(f"Werner eta={eta}: C={c:.4f} U_roof={roof_from_concurrence(c):.6f}")

    table("13. Tripartite: Gini residual vs tangle")
    states = {
        "GHZ": {"000": 1, "111": 1},
        "W": {"100": 1, "010": 1, "001": 1},
        "genW(2,1,1)": {"100": 2, "010": 1, "001": 1},
        "Acin t=1": {"000": 1, "100": 1, "101": 1, "110": 1},
        "Acin t=2": {"000": 1, "100": 2, "101": 1, "110": 1},
        "biseparable AB": {"000": 1, "110": 1},
        "product": {"000": 1},
    }
    for name, terms in states.items():
        r = analyze_3qubit(state_from_terms(terms))
        print(f"{name:16s} cut U={[round(r['cuts'][a], 6) for a in range(3)]} "
              f"pair C={[round(r['pairs'][k], 6) for k in sorted(r['pairs'])]} "
              f"residual={[round(r['residual'][a], 6) for a in range(3)]} "
              f"tangle={[round(r['tangle'][a], 6) for a in range(3)]}")
    print("W: residual = 2/3 - 2(1-sqrt(5)/3) = "
          f"{2 / 3 - 2 * roof_from_concurrence(2 / 3):.6f} > 0, tangle = 0")
    gaps = [monogamy_gap(x / 20, y / 20) for x in range(21) for y in range(21 - x)]
    print(f"monogamy gap f(sqrt(x+y))-f(sqrt(x))-f(sqrt(y)) on grid: "
          f"min={min(gaps):.2e} (0 only when x=0 or y=0)")

    table("14. Random three-qubit states: residual sign (seeded)")
    rng = random.Random(7)
    kept = neg = 0
    min_res = 1.0
    for _ in range(600):
        psi = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(8)]
        r = analyze_3qubit(psi)
        if min(r["cuts"].values()) < 0.3:
            continue
        kept += 1
        m = min(r["residual"].values())
        min_res = min(min_res, m)
        if m < -1e-6:
            neg += 1
    print(f"{kept} states with all cut U>=0.3: min residual={min_res:.6f}, "
          f"negative residuals={neg}")

    table("15. Scaling with local dimension (uniform and near-product)")
    for d in (2, 4, 16, 256, 4096):
        flat = rank_uniform(d, d)
        print(f"d={d}: uniform H={log2(d):.1f} bits, U_p={uniformity_p(flat)}, "
              f"U_lam={uniformity_lambda(flat):.6f}, "
              f"concurrence-type={concurrence_generalized(flat):.6f}")
    for d in (4, 16, 256):
        p = tuple([F(d - 1, d)] + [F(1, d * (d - 1))] * (d - 1))
        print(f"d={d}: near-product (d-1)/d + spread tail: "
              f"U_p={uniformity_p(p)} H={entropy(p):.4f}")

    print(f"\nTotal benchmark time: {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
