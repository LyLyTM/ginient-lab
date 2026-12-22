"""Exact small-system simulation of Gini-Uniformity entanglement.

Reconstruction note: only the abstract of arXiv:2612.30566 was readable
(the full-text link on the abs page was misdirected), and the abstract
does not print the defining formula.  This lab therefore studies the two
natural reconstructions explicitly and labels every result by variant:

* ``U_p`` -- normalized Gini uniformity of the Schmidt *probabilities*
  ``p_i = lambda_i^2`` over the full local dimension ``d`` (zeros kept):

      G(p)  = sum_{i,j} |p_i - p_j| / (2d)          (mean of p is 1/d)
      U_p   = 1 - d * G(p) / (d - 1)
            = 1 - sum_{i,j} |p_i - p_j| / (2 (d - 1))

  so a product spectrum gives 0 and the uniform spectrum gives 1.

* ``U_lam`` -- the same construction applied to the Schmidt
  *coefficients* ``lambda_i`` themselves, with the general Gini formula
  ``sum|x_i-x_j| / (2 d^2 mean(x))`` and the same normalization.

* ``U_rank`` -- ``U_p`` restricted to the nonzero Schmidt probabilities
  (``d`` replaced by the Schmidt rank; rank 1 is defined as 0).

Everything in the verification path is exact ``Fraction`` arithmetic;
floats appear only where the quantity is intrinsically irrational
(entropy values, ``sum lambda_i``, concurrences of generic states) and
are labelled as such.  Entropy *comparisons* of rational spectra are
exact (see :func:`entropy_compare`).
"""

from decimal import Decimal, getcontext
from fractions import Fraction
from math import log2, sqrt

getcontext().prec = 60


# ---------------------------------------------------------------- spectra

def as_spectrum(p):
    """Validate and return a spectrum as a tuple of Fractions."""
    p = tuple(Fraction(x) for x in p)
    if len(p) < 2:
        raise ValueError("local dimension must be at least 2")
    if any(x < 0 for x in p):
        raise ValueError("Schmidt probabilities must be nonnegative")
    if sum(p) != 1:
        raise ValueError("Schmidt probabilities must sum to 1")
    return p


def sorted_desc(p):
    return tuple(sorted(as_spectrum(p), reverse=True))


def gini_p(p):
    """Gini coefficient of the Schmidt probabilities (exact)."""
    p = as_spectrum(p)
    d = len(p)
    return sum(abs(a - b) for a in p for b in p) / (2 * d)


def uniformity_p(p):
    """Normalized Gini uniformity of Schmidt probabilities (exact).

    0 for a product spectrum, 1 for the uniform spectrum, in any
    local dimension ``d`` (zeros are kept: padding dilutes it).
    """
    p = as_spectrum(p)
    d = len(p)
    return 1 - sum(abs(a - b) for a in p for b in p) / (2 * (d - 1))


def uniformity_p_sorted(p):
    """Same as :func:`uniformity_p` via the sorted-coefficient form.

    For ``p`` sorted descending,
    ``U_p = 1 - sum_i (d - 2i + 1) p_i / (d - 1)`` (``i`` 1-based),
    a piecewise-linear concave function of ``p``.
    """
    p = sorted_desc(p)
    d = len(p)
    return 1 - sum(Fraction(d - 2 * (i + 1) + 1) * x
                   for i, x in enumerate(p)) / (d - 1)


def uniformity_rank(p):
    """``U_p`` over nonzero Schmidt probabilities only (exact)."""
    nz = [x for x in as_spectrum(p) if x > 0]
    if len(nz) == 1:
        return Fraction(0)
    return uniformity_p(nz)


def uniformity_lambda_from_lambda(lams):
    """Normalized Gini uniformity of Schmidt coefficients (exact).

    ``lams`` are the Schmidt coefficients themselves (Fractions with
    ``sum(lams^2) == 1``); this is exact when the coefficients are
    rational, e.g. flat spectra.
    """
    lams = tuple(Fraction(x) for x in lams)
    d = len(lams)
    if d < 2 or any(x < 0 for x in lams) or sum(x * x for x in lams) != 1:
        raise ValueError("need nonnegative coefficients with sum of squares 1")
    total = sum(lams)
    gini = sum(abs(a - b) for a in lams for b in lams) / (2 * d * total)
    return 1 - d * gini / (d - 1)


def uniformity_lambda(p):
    """Float version of the lambda variant from probabilities ``p``."""
    p = as_spectrum(p)
    d = len(p)
    lams = [sqrt(float(x)) for x in p]
    total = sum(lams)
    gini = sum(abs(a - b) for a in lams for b in lams) / (2 * d * total)
    return 1.0 - d * gini / (d - 1)


def rank_uniform(d, r):
    """Spectrum flat on ``r`` of ``d`` levels: ``(1/r, ..., 1/r, 0...)``."""
    if not 1 <= r <= d:
        raise ValueError("need 1 <= r <= d")
    return tuple([Fraction(1, r)] * r + [Fraction(0)] * (d - r))


def purity(p):
    p = as_spectrum(p)
    return sum(x * x for x in p)


def linear_entropy_norm(p):
    """``(1 - sum p_i^2) / (1 - 1/d)``: Gini-Simpson, normalized (exact)."""
    p = as_spectrum(p)
    d = len(p)
    return (1 - purity(p)) / (1 - Fraction(1, d))


def entropy(p):
    """Von Neumann entropy in bits (float presentation)."""
    return -sum(float(x) * log2(float(x)) for x in as_spectrum(p) if x > 0)


def entropy_compare(p, q):
    """Exact sign of ``H(p) - H(q)`` for rational spectra.

    With a common denominator ``D`` and counts ``n_i = D p_i``,
    ``H(p) = log2 D - (1/D) sum_i n_i log2 n_i``; comparing entropies
    is comparing the integers ``prod_i n_i^{n_i}`` (smaller product,
    larger entropy).  No floating point is involved.
    """
    p, q = as_spectrum(p), as_spectrum(q)
    from math import gcd
    den = 1
    for x in p + q:
        den = den * x.denominator // gcd(den, x.denominator)

    def key(spec):
        out = 1
        for x in spec:
            n = int(x * den)
            if n > 0:
                out *= n ** n
        return out

    kp, kq = key(p), key(q)
    if kp == kq:
        return 0
    return 1 if kp < kq else -1


def schmidt_sum(p):
    """``S = sum lambda_i`` (float).  ``S^2`` is the PPT/realignment
    trace norm of a pure state; negativity is ``(S^2 - 1) / 2``."""
    return sum(sqrt(float(x)) for x in as_spectrum(p))


def schmidt_sum_decimal(p):
    """``S`` in 60-digit Decimal, for ordering census spectra."""
    return sum(Decimal(x.numerator).sqrt() / Decimal(x.denominator).sqrt()
               for x in as_spectrum(p) if x > 0)


def ppt_bound(p):
    """``(S^2 - 1) / (d - 1)`` (float): candidate PPT/realignment bound."""
    p = as_spectrum(p)
    return (schmidt_sum(p) ** 2 - 1.0) / (len(p) - 1)


def concurrence_generalized(p):
    """``sqrt(2 (1 - sum p_i^2))`` (float), saturates at ``sqrt(2)``."""
    return sqrt(2.0 * (1.0 - float(purity(p))))


# ------------------------------------------------------------- majorization

def majorizes(p, q):
    """True iff ``p`` majorizes ``q`` (``p`` more concentrated).

    Nielsen: a deterministic LOCC conversion ``psi -> phi`` exists iff
    ``lambda_psi`` is majorized by ``lambda_phi``, i.e. the target
    spectrum majorizes the source spectrum.
    """
    p, q = sorted_desc(p), sorted_desc(q)
    if len(p) != len(q):
        raise ValueError("same local dimension required")
    sp = sq = Fraction(0)
    for a, b in zip(p, q):
        sp += a
        sq += b
        if sp < sq:
            return False
    return True


def vidal_probability(p, q):
    """Max probability of LOCC conversion ``p -> q`` (Vidal), exact.

    ``P = min_l (sum_{i>=l} p_i) / (sum_{i>=l} q_i)`` over tails of the
    descending spectra; a zero denominator tail contributes ``+inf``
    (skipped), while a zero numerator tail against a positive
    denominator forces ``P = 0`` (Schmidt rank cannot grow).
    """
    p, q = sorted_desc(p), sorted_desc(q)
    if len(p) != len(q):
        raise ValueError("same local dimension required")
    best = Fraction(1)
    tp = tq = Fraction(0)
    for a, b in zip(reversed(p), reversed(q)):
        tp += a
        tq += b
        if tq == 0:
            continue
        best = min(best, tp / tq)
    return best


def robin_hood(p, i, j, delta):
    """Transfer ``delta`` from entry ``i`` to entry ``j`` (exact)."""
    p = list(as_spectrum(p))
    delta = Fraction(delta)
    p[i] -= delta
    p[j] += delta
    return as_spectrum(p)


def spectra(d, den):
    """All descending spectra of dimension ``d`` with denominator ``den``.

    These are the partitions of ``den`` into at most ``d`` parts,
    padded with zeros -- every rational spectrum with that denominator,
    up to permutation.
    """
    def rec(rem, parts, maxv, cur):
        if parts == 1:
            if rem <= maxv:
                yield cur + [rem]
            return
        for v in range(min(maxv, rem), -1, -1):
            if v * parts < rem:
                break
            yield from rec(rem - v, parts - 1, v, cur + [v])

    for counts in rec(den, d, den, []):
        yield tuple(Fraction(v, den) for v in counts)


# ------------------------------------------------- two-qubit convex roof

def roof_from_concurrence(c):
    """Convex roof of ``U_p`` for a two-qubit mixed state (float).

    For a pure two-qubit state with concurrence ``C`` the spectrum is
    ``((1+sqrt(1-C^2))/2, (1-sqrt(1-C^2))/2)`` and
    ``U_p = f(C) := 1 - sqrt(1 - C^2)``, which is increasing and convex
    on ``[0, 1]``.  Jensen plus the definition of concurrence as a
    convex roof gives ``U_roof(rho) >= f(C(rho))`` for every
    decomposition; Wootters' optimal decomposition (all pure states
    with the same concurrence ``C(rho)``) attains it.
    """
    if not 0.0 <= c <= 1.0:
        raise ValueError("concurrence in [0, 1]")
    return 1.0 - sqrt(1.0 - c * c)


def monogamy_gap(x, y):
    """``f(sqrt(x+y)) - f(sqrt(x)) - f(sqrt(y))`` for ``x, y >= 0``,
    ``x + y <= 1`` (float).  Always ``>= 0``: it equals
    ``sqrt(1-x) + sqrt(1-y) - 1 - sqrt(1-x-y)`` up to sign, and
    squaring reduces to ``(1-a)(1-b) >= 0`` with ``a = 1-x, b = 1-y``.
    Equality iff ``x = 0`` or ``y = 0``.
    """
    return (roof_from_concurrence(sqrt(x + y))
            - roof_from_concurrence(sqrt(x))
            - roof_from_concurrence(sqrt(y)))


# ------------------------------------------------------- three-qubit states
# Generic float analysis with a hand-written Jacobi eigensolver for
# Hermitian matrices (standard library only).

def _jacobi_eig(matrix):
    """Eigenvalues/vectors of a small Hermitian matrix (lists of complex).

    Returns (eigenvalues, eigenvector columns as lists).
    """
    n = len(matrix)
    a = [row[:] for row in matrix]
    v = [[1.0 + 0j if i == j else 0j for j in range(n)] for i in range(n)]
    for _ in range(200):
        off = max((abs(a[i][j]) for i in range(n) for j in range(n) if i != j),
                  default=0.0)
        if off < 1e-14:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(a[p][q]) < 1e-15:
                    continue
                app, aqq, apq = a[p][p].real, a[q][q].real, a[p][q]
                phase = apq / abs(apq)
                tau = (aqq - app) / (2.0 * abs(apq))
                t = (1.0 if tau >= 0 else -1.0) / (abs(tau) + sqrt(1.0 + tau * tau))
                c = 1.0 / sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    akp, akq = a[k][p], a[k][q]
                    a[k][p] = c * akp - s * phase.conjugate() * akq
                    a[k][q] = s * phase * akp + c * akq
                for k in range(n):
                    apk, aqk = a[p][k], a[q][k]
                    a[p][k] = c * apk - s * phase * aqk
                    a[q][k] = s * phase.conjugate() * apk + c * aqk
                for k in range(n):
                    vkp, vkq = v[k][p], v[k][q]
                    v[k][p] = c * vkp - s * phase.conjugate() * vkq
                    v[k][q] = s * phase * vkp + c * vkq
    return [a[i][i].real for i in range(n)], v


def _matmul(a, b):
    n, m, k = len(a), len(b[0]), len(b)
    return [[sum(a[i][t] * b[t][j] for t in range(k)) for j in range(m)]
            for i in range(n)]


def partial_trace(psi, keep):
    """Reduced density matrix of a 3-qubit pure state (amplitudes list
    of 8 complex, qubit 0 most significant), keeping qubits ``keep``."""
    keep = list(keep)
    rest = [i for i in range(3) if i not in keep]
    dim = 2 ** len(keep)
    rho = [[0j] * dim for _ in range(dim)]
    for x in range(8):
        for y in range(8):
            if all(((x >> (2 - i)) & 1) == ((y >> (2 - i)) & 1) for i in rest):
                ix = sum(((x >> (2 - q)) & 1) << (len(keep) - 1 - t)
                         for t, q in enumerate(keep))
                iy = sum(((y >> (2 - q)) & 1) << (len(keep) - 1 - t)
                         for t, q in enumerate(keep))
                rho[ix][iy] += psi[x] * psi[y].conjugate()
    return rho


def concurrence_2q(rho):
    """Wootters concurrence of a two-qubit density matrix (float)."""
    yy = [[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]]
    tilde = [[sum(yy[i][t] * rho[t][s].conjugate() * yy[s][j]
                   for t in range(4) for s in range(4))
              for j in range(4)] for i in range(4)]
    evals, evecs = _jacobi_eig(rho)
    sqrt_rho = [[sum(evecs[i][t] * sqrt(max(evals[t], 0.0))
                      * evecs[j][t].conjugate() for t in range(4))
                 for j in range(4)] for i in range(4)]
    middle = _matmul(_matmul(sqrt_rho, tilde), sqrt_rho)
    # symmetrize against rounding
    middle = [[(middle[i][j] + middle[j][i].conjugate()) / 2
               for j in range(4)] for i in range(4)]
    roots = sorted((sqrt(max(e, 0.0)) for e in _jacobi_eig(middle)[0]),
                   reverse=True)
    return max(0.0, roots[0] - roots[1] - roots[2] - roots[3])


def analyze_3qubit(psi):
    """Cut uniformities, pair concurrences, Gini residual, tangle.

    ``psi``: 8 amplitudes (qubit 0 most significant), normalized here.
    The Gini residual for party ``a`` is
    ``U_p(a|rest) - U_roof(pair a,b) - U_roof(pair a,c)`` with the
    convex-roof formula :func:`roof_from_concurrence`; the tangle is
    the usual ``C^2(a|rest) - C^2(a,b) - C^2(a,c)``.
    """
    norm = sqrt(sum(abs(z) ** 2 for z in psi))
    psi = [z / norm for z in psi]
    pairs = {}
    for pair in [(0, 1), (0, 2), (1, 2)]:
        pairs[pair] = concurrence_2q(partial_trace(psi, pair))
    cuts, residual, tangle = {}, {}, {}
    for a in range(3):
        rho = partial_trace(psi, [a])
        evals = sorted(_jacobi_eig(rho)[0], reverse=True)
        cuts[a] = 2.0 * max(evals[1], 0.0)  # U_p for d=2 is 2 * p_min
        c_cut = 2.0 * sqrt(max(evals[0] * evals[1], 0.0))
        others = [o for o in range(3) if o != a]
        pair_cs = [pairs[tuple(sorted((a, o)))] for o in others]
        residual[a] = cuts[a] - sum(roof_from_concurrence(c) for c in pair_cs)
        tangle[a] = c_cut ** 2 - sum(c * c for c in pair_cs)
    return {"cuts": cuts, "pairs": pairs, "residual": residual,
            "tangle": tangle}


def state_from_terms(terms):
    """Amplitudes from ``{bitstring: amplitude}``."""
    psi = [0j] * 8
    for bits, amp in terms.items():
        psi[int(bits, 2)] = amp
    return psi
