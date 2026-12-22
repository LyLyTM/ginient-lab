import random
import unittest
from fractions import Fraction
from math import sqrt

from ginient_lab.core import (
    analyze_3qubit, entropy_compare, gini_p, linear_entropy_norm,
    majorizes, monogamy_gap, ppt_bound, purity, rank_uniform,
    robin_hood, roof_from_concurrence, schmidt_sum, spectra,
    state_from_terms, uniformity_lambda, uniformity_lambda_from_lambda,
    uniformity_p, uniformity_p_sorted, uniformity_rank, vidal_probability,
)

F = Fraction


class TestUniformityP(unittest.TestCase):
    def test_product_and_uniform(self):
        for d in range(2, 9):
            self.assertEqual(uniformity_p(rank_uniform(d, 1)), 0)
            self.assertEqual(uniformity_p(rank_uniform(d, d)), 1)

    def test_flat_rank_formula(self):
        for d in range(2, 10):
            for r in range(1, d + 1):
                self.assertEqual(uniformity_p(rank_uniform(d, r)),
                                 F(r - 1, d - 1))
                self.assertEqual(uniformity_rank(rank_uniform(d, r)),
                                 0 if r == 1 else 1)

    def test_sorted_form_matches(self):
        for d in (3, 4, 5):
            for p in spectra(d, 12):
                self.assertEqual(uniformity_p(p), uniformity_p_sorted(p))

    def test_permutation_invariant(self):
        p = (F(1, 2), F(1, 4), F(1, 4), F(0))
        self.assertEqual(uniformity_p(p),
                         uniformity_p(tuple(reversed(p))))

    def test_gini_relation(self):
        p = (F(1, 2), F(1, 4), F(1, 4), F(0))
        self.assertEqual(uniformity_p(p), 1 - 4 * gini_p(p) / 3)

    def test_two_qubit_form(self):
        for t in (F(0), F(1, 10), F(1, 4), F(1, 2)):
            self.assertEqual(uniformity_p((1 - t, t)), 2 * t)

    def test_rank_discontinuity(self):
        eps = F(1, 10 ** 6)
        p = (F(1, 2) - eps / 2, F(1, 2) - eps / 2, eps)
        self.assertLess(abs(uniformity_rank(p) - F(1, 2)), F(1, 1000))
        self.assertEqual(uniformity_rank((F(1, 2), F(1, 2), F(0))), 1)
        self.assertEqual(uniformity_p((F(1, 2), F(1, 2), F(0))), F(1, 2))

    def test_linear_in_sorted_chamber(self):
        sp = list(spectra(4, 12))
        for p in sp:
            for q in sp:
                mid = tuple((a + b) / 2 for a, b in zip(p, q))
                self.assertEqual(uniformity_p(mid),
                                 (uniformity_p(p) + uniformity_p(q)) / 2)

    def test_concave_across_orderings(self):
        for p in spectra(4, 12):
            q = tuple(reversed(p))
            mid = tuple((a + b) / 2 for a, b in zip(p, q))
            self.assertGreaterEqual(uniformity_p(mid), uniformity_p(p))

    def test_lipschitz_l1(self):
        sp = list(spectra(4, 12))
        for p in sp:
            for q in sp:
                l1 = sum(abs(a - b) for a, b in zip(p, q))
                self.assertLessEqual(abs(uniformity_p(p) - uniformity_p(q)), l1)


class TestLambdaVariant(unittest.TestCase):
    def test_flat_spectra_agree_with_p(self):
        # Gini is scale invariant: flat lambda and flat p coincide.
        for d in (4, 8):
            for r in (2, d // 2, d):
                self.assertAlmostEqual(
                    uniformity_lambda(rank_uniform(d, r)),
                    float(uniformity_p(rank_uniform(d, r))), places=12)

    def test_exact_rational_coefficients(self):
        # lambda = (3/5, 4/5): p = (9/25, 16/25)
        u = uniformity_lambda_from_lambda([F(3, 5), F(4, 5)])
        self.assertEqual(u, F(6, 7))
        self.assertAlmostEqual(uniformity_lambda([F(9, 25), F(16, 25)]),
                               6 / 7, places=12)
        self.assertEqual(uniformity_p([F(9, 25), F(16, 25)]), F(18, 25))

    def test_robin_hood_monotone_seeded(self):
        rng = random.Random(20261222)
        for _ in range(2000):
            d = rng.choice([3, 4, 5])
            x = [rng.expovariate(1.0) for _ in range(d)]
            tot = sum(x)
            p = tuple(sorted((F(v / tot).limit_denominator(10 ** 6)
                              for v in x), reverse=True))
            p = p[:-1] + (1 - sum(p[:-1]),)
            if min(p) < 0:
                continue
            i, j = sorted(rng.sample(range(d), 2))
            if p[i] <= p[j]:
                continue
            q = robin_hood(p, i, j, (p[i] - p[j]) / 4)
            self.assertGreaterEqual(uniformity_p(q), uniformity_p(p))
            self.assertGreaterEqual(uniformity_lambda(q),
                                    uniformity_lambda(p) - 1e-12)


class TestComparisons(unittest.TestCase):
    def test_entropy_compare_exact_equal(self):
        a = (F(1, 4),) * 4 + (F(0),)
        b = (F(1, 2), F(1, 8), F(1, 8), F(1, 8), F(1, 8))
        self.assertEqual(entropy_compare(a, b), 0)
        self.assertEqual(uniformity_p(a), F(3, 4))
        self.assertEqual(uniformity_p(b), F(5, 8))

    def test_entropy_compare_sign(self):
        self.assertEqual(entropy_compare((F(1, 2), F(1, 2)),
                                         (F(3, 4), F(1, 4))), 1)
        self.assertEqual(entropy_compare((F(3, 4), F(1, 4)),
                                         (F(1, 2), F(1, 2))), -1)

    def test_same_u_different_entropy(self):
        p = (F(5, 6), F(1, 12), F(1, 12), F(0))
        q = (F(3, 4), F(1, 4), F(0), F(0))
        self.assertEqual(uniformity_p(p), uniformity_p(q))
        self.assertNotEqual(entropy_compare(p, q), 0)

    def test_same_purity_different_u_den20(self):
        p = (F(7, 10), F(1, 10), F(1, 10), F(1, 10))
        q = (F(3, 5), F(2, 5), F(0), F(0))
        self.assertEqual(purity(p), purity(q))
        self.assertNotEqual(uniformity_p(p), uniformity_p(q))

    def test_same_schmidt_sum_different_u(self):
        p = (F(3, 4), F(1, 12), F(1, 12), F(1, 12))
        q = (F(1, 3), F(1, 3), F(1, 3), F(0))
        self.assertAlmostEqual(schmidt_sum(p), sqrt(3), places=12)
        self.assertAlmostEqual(schmidt_sum(q), sqrt(3), places=12)
        self.assertEqual(uniformity_p(p), F(1, 3))
        self.assertEqual(uniformity_p(q), F(2, 3))

    def test_census_counts(self):
        self.assertEqual(len(list(spectra(4, 12))), 34)
        self.assertEqual(len({uniformity_p(p) for p in spectra(4, 12)}), 17)
        self.assertEqual(len(list(spectra(5, 12))), 47)


class TestBounds(unittest.TestCase):
    def test_below_linear_entropy_census(self):
        for d in (3, 4, 5):
            for p in spectra(d, 12):
                self.assertLessEqual(uniformity_p(p), linear_entropy_norm(p))

    def test_linear_entropy_equality_only_flat_or_product(self):
        for p in spectra(4, 12):
            if uniformity_p(p) == linear_entropy_norm(p):
                self.assertIn(p, [rank_uniform(4, 1), rank_uniform(4, 4)])

    def test_below_ppt_bound_census(self):
        for d in (3, 4, 5):
            for p in spectra(d, 12):
                self.assertLessEqual(float(uniformity_p(p)),
                                     ppt_bound(p) + 1e-12)

    def test_ppt_bound_equality_flat(self):
        for d in (3, 4, 5, 8):
            for r in range(1, d + 1):
                p = rank_uniform(d, r)
                self.assertAlmostEqual(float(uniformity_p(p)),
                                       ppt_bound(p), places=12)

    def test_no_linear_lower_bound_d2(self):
        # U_p / (S^2 - 1) = sqrt(t/(1-t)) -> 0 as t -> 0
        for t in (F(1, 10), F(1, 100), F(1, 10000)):
            p = (1 - t, t)
            ratio = float(uniformity_p(p)) / ppt_bound(p)
            self.assertAlmostEqual(ratio, sqrt(float(t / (1 - t))), places=9)


class TestLOCC(unittest.TestCase):
    def test_majorization_monotone_census(self):
        sp = list(spectra(4, 12))
        for p in sp:
            for q in sp:
                if majorizes(p, q):
                    self.assertLessEqual(uniformity_p(p), uniformity_p(q))

    def test_vidal_probabilities(self):
        src = (F(9, 10), F(1, 10))
        self.assertEqual(vidal_probability(src, (F(1, 2), F(1, 2))), F(1, 5))
        self.assertEqual(vidal_probability(src, (F(3, 4), F(1, 4))), F(2, 5))
        self.assertEqual(vidal_probability((F(1, 2), F(1, 2), F(0), F(0)),
                                           rank_uniform(4, 4)), 0)
        self.assertEqual(vidal_probability(rank_uniform(4, 4),
                                           (F(1), F(0), F(0), F(0))), 1)


class TestTripartite(unittest.TestCase):
    def test_roof_formula(self):
        self.assertEqual(roof_from_concurrence(0.0), 0.0)
        self.assertEqual(roof_from_concurrence(1.0), 1.0)
        self.assertAlmostEqual(roof_from_concurrence(2 / 3),
                               1 - sqrt(5) / 3, places=12)

    def test_monogamy_gap_nonnegative(self):
        for x in range(21):
            for y in range(21 - x):
                self.assertGreaterEqual(monogamy_gap(x / 20, y / 20), -1e-12)
        self.assertAlmostEqual(monogamy_gap(0.0, 0.5), 0.0, places=12)
        self.assertGreater(monogamy_gap(0.25, 0.25), 0.0)

    def test_ghz(self):
        r = analyze_3qubit(state_from_terms({"000": 1, "111": 1}))
        for a in range(3):
            self.assertAlmostEqual(r["residual"][a], 1.0, places=6)
            self.assertAlmostEqual(r["tangle"][a], 1.0, places=6)

    def test_w_residual_positive_tangle_zero(self):
        r = analyze_3qubit(state_from_terms(
            {"100": 1, "010": 1, "001": 1}))
        for a in range(3):
            self.assertAlmostEqual(r["residual"][a],
                                   2 / 3 - 2 * (1 - sqrt(5) / 3), places=6)
            self.assertAlmostEqual(r["tangle"][a], 0.0, places=6)

    def test_acin_family(self):
        r = analyze_3qubit(state_from_terms(
            {"000": 1, "100": 1, "101": 1, "110": 1}))
        for a in range(3):
            self.assertAlmostEqual(r["tangle"][a], 0.0, places=6)
            self.assertGreater(r["residual"][a], 0.02)

    def test_biseparable_and_product_residual_zero(self):
        for terms in ({"000": 1, "110": 1}, {"000": 1}):
            r = analyze_3qubit(state_from_terms(terms))
            for a in range(3):
                self.assertAlmostEqual(r["residual"][a], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
