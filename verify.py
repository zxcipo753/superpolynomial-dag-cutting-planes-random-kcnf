#!/usr/bin/env python3
"""Finite checks for the three Cutting Planes lower bounds.

Run alongside main.tex with python3 -I -B -W error verify.py (Python 3.8+).
The checks use exact integers and fractions except for the numerical probes
of moments, Fourier transforms and integrals, which have explicit tolerances.
They do not prove the analytic estimates or quantify over refutations.
"""
import cmath
import math
import re
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import ceil, comb, cos, exp, floor, fsum, log, pi, sin, sqrt
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError("Run without -O so all assertions execute")


def dot(a, b):
    assert len(a) == len(b)
    return sum(x * y for x, y in zip(a, b))


def sub(a, b):
    assert len(a) == len(b)
    return tuple(x - y for x, y in zip(a, b))


def scale(t, a):
    return tuple(t * x for x in a)


def sq(a):
    return dot(a, a)


def subsets(s, limit=None):
    s = tuple(sorted(s))
    if limit is None:
        limit = len(s)
    for i in range(limit + 1):
        for choice in combinations(s, i):
            yield frozenset(choice)


def manuscript_parameters():
    """Check transcription separately from the arithmetic tests below."""
    source = Path(__file__).with_name("main.tex").read_text(encoding="utf-8")
    body = source.split(r"\begin{abstract}", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    # Exclude reference locators and the table-of-contents formatting.
    body = re.sub(r"\\cite(?:\[[^]]*\])?\{[^}]+\}|\\makeatletter.*?\\makeatother",
                  "", body, flags=re.S)
    # Keep trailing zeros. A new numerical value requires checking its use.
    numbers = set("""
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 24 27
        28 29 32 37 38 40 49 50 64 100 101 102 128 200 256 512 1000 1024 4096
        0.00001 0.000015 0.00003 0.0004 0.001 0.002 0.003 0.004 0.005 0.008
        0.01 0.010 0.02 0.025 0.030 0.035 0.04 0.05 0.06 0.065 0.07 0.09
        0.10 0.11 0.12 0.120 0.125 0.13 0.130 0.132 0.138 0.14 0.16 0.165
        0.17 0.18 0.180 0.186 0.19 0.190 0.2 0.20 0.21 0.220 0.225 0.240
        0.255 0.270 0.280 0.290 0.32 0.33 0.34 0.355 0.39997 0.40 0.405
        0.420 0.45 0.49 0.4965 0.540 0.840 0.965 0.980 0.985 0.990 0.991
        0.993 1.105 1.115 2.105 2.11 2.115 8.5 8.7 9.04
    """.split())
    used = set(re.findall(r"\d+(?:\.\d+)?", body))
    assert used == numbers, ("unexpected", used-numbers, "missing", numbers-used)

    def compact(s):
        return "".join(s.split())

    # Check all cells in order, including the two rows defining moving fits.
    tables = re.findall(r"\\begin\{(array|tabular)\}[^\n]*\n(.*?)\\end\{\1\}", body, re.S)
    expected = (
        r"""k&\gamma& k-1-\gamma &\text{initial closure threshold}\\ \hline
            k\ge4 &11/4& k-15/4\ge1/4 &5/2\\
            3&15/8&1/8&7/4""",
        r"""\toprule
            Quantity & Bound or choice\\
            \midrule
            Large-support positions in a proposed short interval & \(aN_*\)\\
            Prepared exact rank and leverage & \(18,\ n^{-0.993}\)\\
            Additional directions and combined leverage & \(n^{0.125},\ n^{-0.840}\)\\
            Picks and recorded drops & \(Q=\lceil L^9\rceil,\ K=\lceil L^{10}\rceil\)\\
            Squared correlations for a unit test & \(E_*\)\\
            New integral pairings per comparison & \(4n^{0.990}\)\\
            Radius increment and Gaussian width & \(\Delta=n^{-0.125},\ \sigma=n^{-0.190}\)\\
            \bottomrule""",
        r"""b_i=w_{T_i}-\operatorname{proj}_{U|_{T_i}}w_{T_i},
                 & B_i=\norm{b_i},\\[2pt]
            v_i=w_{T_i}-\operatorname{proj}_{\mathcal M|_{T_i}}w_{T_i},
                 & V_i=\norm{v_i}.""",
        r"""\toprule
            Input & Range & Number of intervals\\
            \midrule
            Under \eqref{eq:growth} & \(0<\beta<1\) & \(\Omega(n^{1-\beta})\)\\
            Width three & \(0<\beta\le1/3\) & \(\Omega(n^{(1-\beta)/2})\)\\
            Width three & \(1/3<\beta<1/2\) & \(\Omega(n^{1-2\beta})\)\\
            \bottomrule""",
    )
    assert len(tables) == len(expected)
    for i, ((_, table), target) in enumerate(zip(tables, expected), 1):
        assert compact(table) == compact(target), ("table", i)

    # Retain the direction of inequalities, signs, powers and rounding.
    formulas = r"""
        2(1-2^{-k})^\alpha\le1
        2(1-2^{-k})^\alpha<1
        n^{\lfloor\log\log(2n)/10\rfloor/1000}
        n^{\Omega(\log n/\log\log n)}
        \frac{n^{2.105}}{\log^{20} n}
        \Omega\!\left(n^{2.115}/\log^{49}n\right)
        \Omega(n^{2.11})
        \frac{n^{3/2}}{\log^{3/2} n}
        L=\log(2n),\quad d=\lfloor10^{-6}L/\log L\rfloor
        \Delta=n^{-0.010},\quad \sigma=n^{-0.030}
        P=L^{5j},\quad Q=\lceil L^3P^2\rceil,\quad K=\lceil P^{32}\rceil
        R_P=PL^3
        L^5\le P\le n^{0.00001}
        (Q+1)(K+1)L\le n^{0.0004}
        |B|\le\delta R/2
        g=1/(8d+16)
        P^3\le n^{0.00003}
        (1+4k)(km/D_0+w)<R/128
        \eta=1/32
        1/10-\eta/2
        \rho=\eta/(20(d+2))
        \gamma=15/4
        h=7/2
        \max_i \operatorname{lev}_i(M)\le n^{-0.40}
        \dist(u,\Z^J)\le n^{0.10}
        \dist(u,\Lambda)\le n^{0.13}
        S=n^{0.14}
        (CL)^{d+2}(1+n^{0.004})\le n^{0.005}
        n^{-0.39997}
        \tfrac12 n^{0.000015}
        \lfloor n^{0.32}\rfloor
        \|D(X-y_G)\|\le\Delta/4
        L\le W\le n^{0.001}
        (15/128)\|a\|^2
        \|\theta\|>n^{0.06}
        \dist(z+\pi q,\pi\Z^G)>n^{0.07}
        R'\le n^{0.02}
        |(p_0)_i|>n^{-0.025}
        0<\delta_0<c_2/(8(1+C_1))
        V_i\ge n^{-0.04} B_i
        N(Q+1)n^{-10}=o(E)
        E=N n^{-0.003}
        b_2/b_1+n^{-0.19}
        3n^{-0.20+0.000015}
        |\langle r_j,e_t\rangle|>10^{-3}
        \|(r_j)_{I_t}\|>P^{-6}
        |I|\le512P^8
        \|v^\circ\|^2\le4C^2Q+Q^2\varepsilon
        N n^{-0.003}R_P^2\left(P^{-2}+9/(Q\rho^2)\right)
        N_{\mathrm{next}}\le 1+N n^{-0.002}
        (d+1)L^2+dP/L^2
        |N(U)|\ge(h+1/8)|U|
        h\ge2,\qquad2h-d\ge1
        M=\lfloor R/(512(1+16d))\rfloor
        0<c<1/100
        \|u\|_\infty\le12c
        \delta=c/4
        \kappa=c^2/12
        b\cdot(X-z)\ge n^{-1}
        C_3\ge 8\sqrt{1+16d}
        C_3^2\ge 1024 C_1
        q=\left\lceil 100 A_0^2/c^2\right\rceil
        B=100(q+A_0^2+(C_2+2)L)
        2c\le b_c\le 12c
        c^2q\le B/2,\quad T+A^2/2\le B/8,\quad \min(B/8,qc/2)>4A^2/c
        k_*=2\lceil C_4\log(2n)\rceil+2
        k_*(m+1)\le M
        \big(1+C_c\rho^{h-2}\big)^p-1\le n^{-40}
        8n^5\exp(-A_0^2/(64C_1))<n^{-3}
        w_0=\lfloor M/4\rfloor
        m=\lfloor M/k_*\rfloor-1
        7/28+\sqrt{13}<4
        [6\cdot2^{14}(s/l)^3]^s
        8\le h\le9,\ |B|\le R/32
        M_1=\lfloor R/10^6\rfloor
        q=\lceil L^{16}\rceil
        B=L^{20}
        L^2>8/c^2
        L^6>32/c
        b_c=10c
        N_*=n^{1.115}/L^{29},\qquad E_*=n^{0.990}/L^9
        2(0.255-0.190)=2(0.190-0.125)=0.130=0.125+0.005
        0.420-3(0.065)=0.225>0.220>0.190
        |G\setminus F|\le n^{0.991}
        \dist(v,\Lambda)\le3n^{0.270}
        S_0=n^{0.280}
        (0.4965-0.280)j\log n
        n^{4+0.280j}\le n^{9.04}
        \dist(m,A)\ge(2-o(1))n^{0.270}
        |G\setminus J|\le n^{0.980}
        V_i\ge n^{-0.180}B_i
        \norm{v_i}_\infty\ge cV_i/(4L^2)
        N\le n^{1.105}
        n^{0.985}
        O(n^{0.120}L^{20})=o(n^{0.125})
        |E_i|\le29Q
        K-29Q
        3k_0(4n^{0.990}+19)
        0<\varepsilon\le1,\ N'\ge1
        \Delta=n^{-0.125},\qquad \sigma=n^{-0.190}
        \norm\lambda>12n^{0.270}
        \norm\theta>n^{0.255}
        r\le n^{0.065}
        \exp(-\Delta^2/(256\sigma^2))
        \sigma/(7\sqrt n)
        (\Delta,\sigma)=(n^{-0.120},n^{-0.186})
        E_*\left(L^8+\frac{9L^{12}}{Qc^2}\right)<n^{0.990}
        \lfloor n^{0.990}\rfloor\lfloor n^{0.125}\rfloor>aN_*
        w=\lfloor M_1/4\rfloor
        m(aN_*-1)
        C_3'=3^4\,2^3\,3^3
        R=\lfloor n/(4C_3')^8\rfloor
        \ell=\lceil L\rceil
        \ell=\lceil n^\beta\rceil
        12\ell\le w_0
        2(3M+1)+2w_0+1+12\ell\le R/16
        (4\Delta+4)^{12}
        D_2=(4\Delta+4)^8
        d_1=(32D_2)^3
        j d_1^{2-j}\le(16D_2)^{-j}
        1\le r\le 2\ell
        C_0=2d_1
        \theta=3/(16d_1)
        C_5=1
        \|a\|_\infty\le1/4
        a_i=\ell b_i/(4R_b)
        e^{7\ell/8}
        C_7-U\sqrt{D_1}\ge\sqrt2 C_0e^{D_3}
        D_1(1/C_8+1/C_6^2)\le1/(4d_1^2 C_7^2)
        D_4>C_5+10
        D_3>2C_5+20
        0<\rho<\min(1/d_1,\theta/200)
        2e^{-D_3\ell}\le n^{-10}
        8e^{-50\ell}
        q=\lceil C_6\sqrt{n\ell}\rceil
        k_*=2\lceil C_9 L\rceil+2
        p^\alpha e^{t-\alpha}(\alpha/t)^\alpha (2-e^{-bt})<1
        (7/8)^5(2-1/16)<1
        (15/16)^{21}(2-1/27)^2<1
        h'=h+1/16
        \eta=\min\{1/k_*,\, c^2/(4096 d_0 L)\}
        H_\beta=n^\beta
        L\le u\le n^\beta
        \Omega_C(n/(u\log n))
        \Omega_C(n^{1-\beta}/\log n)
        \min\{1/k_*,c^2/(4096d_0u)\}
        4\sqrt{d_0u}\le A_0/2
        8e^{2H_\beta-A_0^2/(64C_1)}<n^{-3}
        q=\lceil C_6(\sqrt{n\ell}+\ell^2)\rceil
        \Omega(n/\log n)
    """
    text = compact(body)
    missing = [f.strip() for f in formulas.splitlines() if f.strip() and compact(f) not in text]
    assert not missing, ("missing parameter formulas", missing)


def clause_parameters():
    # Exact powers of n. The incoming rank and the logarithm of volume
    # are both capped by n^rank. The prefix bound is polynomial.
    rank, lev, added = map(Q, ("0.01", "0.40", "0.004"))
    repair, near, penalty, minvol, short = map(
        Q, ("0.10", "0.13", "0.14", "0.16", "0.17"))
    assert repair < near < penalty < minvol < short - rank/2
    assert lev/2 == Q("0.20") and lev/2 - near == Q("0.07")
    assert 2*short == Q("0.34") < lev
    packing, sigma, delta = map(Q, ("0.32", "0.030", "0.010"))
    assert packing < lev and packing + rank == Q("0.33") < Q("0.45")
    depth_scale, p = Q(1, 10**6), Q("0.00001")
    assert 5*depth_scale < p < Q("0.001")
    assert (2+32)*p < Q("0.0004")  # (Q+1)(K+1)L, up to logs
    assert Q("0.003") + Q("0.0004") < added
    assert added + depth_scale < Q("0.005") < rank
    assert lev + Q("0.005") == Q("0.405") < Q("0.45")
    mask = 3*p
    assert mask == Q("0.00003") and mask/2 == Q("0.000015") < repair
    assert lev-mask == Q("0.39997")
    assert lev/2-mask/2 > Q("0.19") > 32*p
    assert Q("0.05")+mask/2 < Q("0.06") < lev/2
    assert 4*p < Q("0.05") and mask/2 < Q("0.07")
    assert p < Q("0.04")-delta and 2*p-10 < -Q("0.003")
    assert Q("0.001") < Q("0.002") < Q("0.003") < delta

    theta, distance, inner, bad = map(Q, ("0.06", "0.07", "0.02", "0.025"))
    assert theta < distance < repair
    assert min(2*(theta-sigma), 2*distance) > Q("0.05") > rank
    assert 2*inner > Q("0.035") > rank
    assert lev/2-inner == Q("0.18") and lev/2-2*inner == Q("0.16")
    assert lev/2-3*inner == Q("0.14") and lev/2-4*inner == Q("0.12") > sigma
    assert 2*(sigma-delta) == Q("0.04") > rank
    assert 8**2*4 == 256  # widening the Gaussian at Delta/8
    bad_count = 2*(distance+bad)
    assert bad_count == Q("0.19") and lev-bad_count == Q("0.21")
    assert min(bad, lev-bad_count) > rank and lev/2-near > bad
    assert 8*Q("0.001") == Q("0.008") < Q("0.05")
    assert Q("0.002") == 2*Q(1, 1000) < Q("0.09") < Q(1, 10) < Q("0.11")
    assert 2**2 * 8**2 == 256 and 2*256 == 512
    assert 2*4+2*6 < 22 < 32  # exceptional indices and scales

    # Exponents of L in Q=L^3 P^2, R_P=P L^3 and the next P=P_old/L^5.
    picks, radius, gap, rho_inverse = 3, 3, 5, 1
    assert 1+picks < gap  # (d+1) Q <= P^3 since P >= L^5
    assert 1+picks < 2*radius and picks > 2*rho_inverse
    assert 1+radius-gap < 0 and 1+2 < gap
    assert 2*radius == 6 and 2*radius-picks+2*rho_inverse <= 6
    assert 8*gap-2*rho_inverse > max(3*gap, 2)
    assert Q(11, 4)-Q(5, 2) == Q(1, 4)
    assert 2*Q(1, 128) < Q(1, 32) and 4*Q(1, 32) == Q(1, 8)
    assert 3*(1-Q(1, 32))/2 > 1
    for depth in range(1, 51):
        assert Q(5, 2)-Q(2*depth+2, 8*depth+16) > 2
        assert Q(3*depth+2, 20*(depth+2)) < 1
        # If n^.001 >= 2, the recurrence gives a singleton.
        assert Q(4, 3) + Q(1, 2)**depth < 2


def weighted_residuals():
    # Five rational (gamma, mu) pairs include an exact drop and a plateau.
    # Independently expand the Gram sum and telescope the loss identity.
    pairs = ((0, 1), (1, 0), (Q(3, 5), Q(4, 5)), (Q(4, 5), Q(3, 5)),
             (Q(12, 13), Q(5, 13)))
    q, eps = 5, Q(1, 10**5)
    count = 0
    for seq in product(pairs, repeat=q):
        gamma, weight = zip(*seq)
        for C in (1, 2):
            mu = [min(1, C*x) for x in weight]
            t = loss = B = 0
            for g, w in zip(gamma, mu):
                assert 0 <= w <= 1 and w*w <= C*C*(1-g*g)
                B += 2*t*w+w*w
                loss += (1-g*g)*(t+w)**2
                t = g*(t+w)
            direct = sq(mu) + 2*sum(mu[i]*mu[j]*math.prod(gamma[i:j])
                                    for i, j in combinations(range(q), 2))
            assert direct == B == t*t+loss
            assert B <= 4*C*C*q
            assert B+eps*sum(mu)**2 <= 4*C*C*q+q*q*eps
            count += 1
    assert count == 6250


def density_endpoints():
    # Expansion table and the first-moment examples.
    for k, gamma, gap, h in ((3, Q(15, 8), Q(1, 8), Q(7, 4)),
                              (4, Q(11, 4), Q(1, 4), Q(5, 2)),
                              (5, Q(11, 4), Q(5, 4), Q(5, 2)),
                              (5, Q(15, 4), Q(1, 4), Q(7, 2))):
        assert k-1-gamma == gap and gamma-h >= Q(1, 8)
        assert gap/2 >= Q(1, 16)
    C3 = 3**4*2**3*3**3
    assert 8*3**3*Q(15, 8)**3 < C3
    assert C3**8 * Q(1, (4*C3)**8) == Q(1, 4)**8
    assert 2*Q(15, 16)**11 < 1 and 2*Q(31, 32)**22 < 1
    # At t=alpha use e<3 and clear the exponent denominators.
    for k, alpha, bt, upper in ((3, Q(5), Q(15, 7), 16),
                                 (4, Q(21, 2), Q(14, 5), 27)):
        p = 1-Q(1, 2**k)
        assert Q(k, 2**k-1)*alpha == bt
        assert 3**bt.numerator < upper**bt.denominator
        assert p**alpha.numerator * (2-Q(1, upper))**alpha.denominator < 1
        # Strict gain over the elementary factor 2, including equality.
        assert 0 < 2-Q(1, upper) < 2


def closure_checks():
    # Four clauses on 17 variables, each size 5 and with nontrivial overlaps.
    rows = [frozenset(x) for x in ((0, 1, 2, 3, 4), (4, 5, 6, 7, 8),
                                   (8, 9, 10, 11, 12), (12, 13, 14, 15, 16))]
    universe = frozenset(range(17))
    ids = frozenset(range(len(rows)))
    neighborhoods = {u: frozenset().union(*(rows[i] for i in u))
                     for u in subsets(ids)}
    assert all(4*len(t) >= 15*len(u) for u, t in neighborhoods.items())

    def close(request, h4):
        scores = [(4*len(t - request) - h4*len(u), u)
                  for u, t in neighborhoods.items()]
        val = min(x for x, u in scores)
        v = frozenset().union(*(u for x, u in scores if x == val))
        assert (val, v) in scores
        c = request | neighborhoods[v]
        assert v == frozenset(i for i in ids if rows[i] <= c)
        for w in subsets(ids - v):
            if w:
                assert 4*len(neighborhoods[w] - c) > h4*len(w)
        return c, v

    def matching(todo, used, copies):
        if not todo:
            return True
        i = min(todo)
        return any(matching(todo - {i}, used.union(t), copies)
                   for t in combinations(rows[i] - used, copies))

    checks = 0
    for req in subsets(universe, 2):
        for h4 in (10, 9):
            pair_c, pair_v = close(req, h4)
            assert matching(ids-pair_v, pair_c, 2)
            assert all(len(rows[i]-pair_c) >= 3 for i in ids-pair_v)
        c, v = close(req, 14)
        assert close(c, 14) == close(c, 13) == (c, v)
        assert matching(ids - v, c, 3)
        for x in universe - c:
            c1, v1 = close(c | {x}, 13)
            assert v <= v1 and c <= c1 and len(c1 - c) <= 21
            assert matching(v1 - v, c, 3)
            picks = frozenset({(x + 3) % 17})
            # Prefix closure is nested when the prepared state grows.
            assert close(c | picks, 13)[0] <= close(c1 | picks, 13)[0]
            checks += 1
    assert checks == 1873


def triple_law():
    patterns = [x for x in product((0, 1), repeat=3) if any(x)]
    eta = Q(1, 32)
    for mu in product((-eta, Q(-1, 40), Q(0), Q(1, 40), eta), repeat=3):
        probs = {x: (Q(1, 5) if sum(x) == 1 else Q(1, 10))
                 for x in patterns}
        for i in range(3):
            low = tuple(int(j == (i+1) % 3) for j in range(3))
            high = tuple(max(low[j], int(i == j)) for j in range(3))
            probs[low] -= mu[i]/2
            probs[high] += mu[i]/2
            assert sub(high, low) == tuple(int(j == i) for j in range(3))
        assert min(probs.values()) >= Q(1, 10)-eta/2 and sum(probs.values()) == 1
        if max(map(abs, mu)) <= Q(1, 40):
            assert min(probs.values()) >= Q(7, 80)
        for i in range(3):
            assert sum(p*(2*x[i]-1) for x, p in probs.items()) == mu[i]
        # The only modulus-one Fourier character on these finite grids is 0.
        for modulus in (2, 3, 5):
            for h in product(range(modulus), repeat=3):
                phases = {dot(h, x) % modulus for x in probs}
                assert (len(phases) == 1) == (not any(h))
    odd = [x for x in patterns if sum(x) % 2]
    assert {sum(x) % 2 for x in odd} == {1}


def pair_law():
    # Two matched pairs and a singleton. Check sharing, reciprocal use,
    # opposite orientations of the third literals, and all label choices.
    eta = Q(1, 32)
    means = (eta, -eta, eta/2, -eta/2, eta)
    owner = (0, 0, 1, 1, 2)
    rates = (Q(1, 8),)*4 + (Q(1, 2),)
    target = tuple(mu/r for mu, r in zip(means, rates))
    assert 4 - 1 - Q(11, 4) == Q(1, 4)
    assert 2 * Q(15, 16)**16 < 1
    for provider in product((2, 3, 4), (0, 1, 4)):
        for signs in product((-1, 1), repeat=2):
            sums = [Q(0)]*5
            counts = [0]*5
            support = set()
            for label in product((0, 1), repeat=3):
                for b, c, s in product((-1, 1), repeat=3):
                    base = (b, -b, c, -c, s)
                    active = [bool(label[i] and not label[owner[j]]
                                   and base[j]*signs[i] == 1)
                              for i, j in enumerate(provider)]
                    active.append(bool(label[2]))
                    randomized = []
                    for i in range(5):
                        if active[owner[i]]:
                            counts[i] += 1
                            sums[i] += target[i]
                            randomized.append(i)
                        else:
                            sums[i] += base[i]
                    for priv in product((-1, 1), repeat=len(randomized)):
                        value = list(base)
                        for i, x in zip(randomized, priv):
                            value[i] = x
                        for i, j in enumerate(provider):
                            assert 1 in (value[2*i], value[2*i+1],
                                         value[j]*signs[i])
                        support.add(tuple(value))
            assert scale(Q(1, 64), sums) == means
            assert scale(Q(1, 64), counts) == rates
            for i in range(5):
                assert any(x[:i]+(-x[i],)+x[i+1:] in support for x in support)
                assert rates[i]*(1-target[i]**2) >= Q(15, 128)

    # Path dependency graph. Freeze the inputs used in S. A covariance
    # entry that can change has both endpoints in the exterior two layers.
    multi = 0
    for length in range(4, 19):
        inputs = [frozenset((i, i+1)) for i in range(length)]
        bad = {0, length-1}
        layers = []
        while True:
            def outer(v):
                return {j for j in range(length) for i in v
                        if inputs[i] & inputs[j]} - v
            one = outer(bad)
            shell = one | outer(bad | one)
            if not shell:
                break
            for i in one:
                for j in set(range(length)) - bad:
                    if inputs[i] & inputs[j]:
                        assert {i, j} <= shell
            assert all(not t & shell for t in layers)
            layers.append(shell)
            bad |= shell
        assert bad == set(range(length)) and layers and all(layers)
        assert len(layers) == (length - 2 + 3)//4
        multi += int(len(layers) > 1)
        residual = tuple(Q((-1)**i, i+1) for i in range(length))
        energy = [sum(residual[i]**2 for i in shell) for shell in layers]
        assert 0 < len(energy)*min(energy) <= sum(energy) <= sq(residual)
        assert sum(energy) == sq(residual[1:-1])
    assert multi == 12


def conditional_covariance():
    # Three pairs followed by a singleton. Each pair reads the first sign
    # of the next group. Average private signs exactly given all four inputs.
    # A stored coordinate is 16 times this conditional mean.
    groups = tuple(product((0, 1), (-1, 1)))
    outputs = frozenset(range(7))
    reads = [frozenset((j//2, j//2+1)) for j in range(6)] + [frozenset({3})]
    means = {}
    for state in product(groups, repeat=4):
        row = []
        for g in range(3):
            label, base = state[g]
            active = label == 1 and state[g+1] == (0, 1)
            row.extend((4, 4) if active else (16*base, -16*base))
        row.append(1 if state[3][0] else 16*state[3][1])
        means[state] = tuple(row)
    assert len(means) == 256
    assert all(sum(col) == 128 for col in zip(*means.values()))

    @lru_cache(None)
    def covariances(exposed):
        classes = {}
        for state, row in means.items():
            key = tuple(state[g] for g in sorted(exposed))
            classes.setdefault(key, []).append(row)
        answer = {}
        assert len(classes) == 4**len(exposed)
        for key, rows in classes.items():
            m = len(rows)
            totals = list(map(sum, zip(*rows)))
            cov = {}
            for i, j in combinations_with_replacement(range(7), 2):
                # Private signs are independent, and each squared output is 1.
                cross = 256*m if i == j else sum(x[i]*x[j] for x in rows)
                cov[i, j] = Q(m*cross-totals[i]*totals[j], (16*m)**2)
            answer[key] = cov
        return answer

    def neighbors(s):
        return {j for j in outputs-s if any(reads[i] & reads[j] for i in s)}

    original = covariances(frozenset())[()]
    example = covariances(frozenset({0, 1}))[((0, 1), (1, 1))]
    assert original[2, 4] == Q(31, 1024) and example[2, 4] == -Q(93, 512)
    classes = entries = changed = beyond_one = 0
    for s in subsets(outputs, 6):
        if not s:
            continue
        exposed = frozenset().union(*(reads[i] for i in s))
        one = neighbors(s)
        shell = one | neighbors(s | one)
        for cov in covariances(exposed).values():
            classes += 1
            for i, j in combinations_with_replacement(sorted(outputs-s), 2):
                entries += 1
                if original[i, j] != cov[i, j]:
                    changed += 1
                    assert i in shell and j in shell
                    assert i in one or j in one
                    beyond_one += int(i not in one or j not in one)
    assert (classes, entries, changed, beyond_one) == (22788, 154692, 120348, 1840)


def area2(rows):
    a, b = rows
    return sq(a)*sq(b) - dot(a, b)**2


def lattice_volume():
    # Rank 2 projector, deletion, and nonprimitive image.
    rows = ((2, 0, 1, 0), (0, 1, 0, 1))
    assert area2(rows) == 10
    levs = []
    for j in range(4):
        lev = sum(Q(x[j]**2, sq(x)) for x in rows)
        levs.append(lev)
        after = tuple(x[:j]+x[j+1:] for x in rows)
        assert area2(after) == area2(rows)*(1 - lev)
    assert sum(levs) == 2
    image = ((2, 0, 0), (0, 1, 1))
    sat = ((1, 0, 0), (0, 1, 1))
    assert area2(image) == 4*area2(sat)
    # Squared volume quotient potential in rank 2 by a shortest vector.
    def phi2(v2, shortest2, s):
        return max(Q(1), Q(v2, shortest2*s*s), Q(v2, s**4))
    for s in range(1, 7):
        assert phi2(2, 1, s) <= phi2(8, 2, s) <= phi2(10, 2, s)
    # Adjunction to a lattice of large minimum. Here a/2 is close to m.
    for t in range(15, 30):
        v, m = (2*t, 1), (t, 0)
        b2 = Q(area2((v, m)), sq(v))
        assert b2 < Q(1, 4)
        old = Q(sq(v), 3**2)
        # 2m-v=(0,-1) attains minimum length 1 in the enlarged lattice.
        assert phi2(area2((v, m)), 1, 3) <= old/4
        for q in range(1, 6):
            for j in range(-4, 5):
                x = sub(scale(q, m), scale(j, v))
                assert sq(x) >= q*q*b2
                assert b2/sq(x) <= Q(1, 4)


def old_periods():
    # The old lattice has generators with target (2,1). Only the last two
    # coordinates survive. One old row vanishes there, the other is 2*(1,1).
    old = ((1, 0, 2, 2), (1, 1, 0, 0))
    y = (Q(1, 2), Q(1, 2), Q(1, 4), Q(1, 2))
    assert tuple(dot(row, y) for row in old) == (2, 1)
    exact = admissible = 0
    for a, b in product((0, 1), repeat=2):
        for c, d in product((Q(j, 4) for j in range(5)), repeat=2):
            if (c+d).denominator != 1:
                continue
            x = (a, b, c, d)
            admissible += 1
            gaps = [dot(u, sub(x, y)) for u in old]
            assert all(g.denominator == 1 and abs(g) < 7 for g in gaps)
            # For these gaps averaging over seventh roots is exact by
            # the cyclic character sum, also checked numerically here.
            numerical = 1.0
            for g in gaps:
                numerical *= sum(cos(2*pi*j*float(g)/7) for j in range(7))/7
            assert abs(numerical - int(not any(gaps))) < 1e-12
            exact += int(not any(gaps))
    assert (admissible, exact) == (28, 5)
    # The continuous sinc factors admit integer translates even far out.
    for j in range(-4, 5):
        base = j*pi/8
        for k in (-10000, -3, -1, 1, 3, 10000):
            t = (base + k*pi)/10
            assert abs(sin(t)/t) <= min(1.0, 1/abs(t)) + 1e-15


def affine_gaussian():
    # A one-parameter affine Gaussian with a variable diagonal loss.
    weights = (Q(1, 3), Q(2, 5), Q(1, 4), Q(3, 7))
    direction = (1, 2, -1, 1)
    penalty = Q(1, 16)
    precision = sum(w*x*x for w, x in zip(weights, direction)) + penalty
    for v in product((-2, 0, 1), repeat=4):
        l = sum(w*x*y for w, x, y in zip(weights, direction, v))
        const = sum(w*y*y for w, y in zip(weights, v))
        minimum = const - l*l/precision
        assert minimum >= 0
        for z in (Q(-1), Q(0), Q(2, 3), -l/precision):
            quadratic = sum(w*(y+x*z)**2 for w, x, y in
                            zip(weights, direction, v)) + penalty*z*z
            assert quadratic == minimum + precision*(z + l/precision)**2
    # Small-block Gaussian comparison against one aperiodic discrete law.
    for t in (0.001, 0.0001):
        vals = []
        for v in product((0, 1), repeat=3):
            if any(v):
                prob = (0.2 if sum(v) == 1 else 0.1)
                vals.append((prob, dot((1, 2, -3), v)*2))
        var = sum(p*x*x for p, x in vals)
        re = sum(p*cos(t*x) for p, x in vals)
        im = sum(p*sin(t*x) for p, x in vals)
        assert abs(re - exp(-var*t*t/2)) + abs(im) <= 100*t**3


def residuals():
    # Nonnested masks and the constant fit. Directly check the identity
    # for the residual inner product, including the contribution on the second mask difference.
    h = 1000**30
    w = (h, -h, h//1000, 7, 3, 4, -1, 0, 2, 1)
    indices = frozenset(range(len(w)))

    def fit(t):
        mean = Q(sum(w[j] for j in t), len(t))
        return mean, tuple(w[j]-mean if j in t else Q(0)
                           for j in range(len(w)))

    fits = [(indices-e, *fit(indices-e)) for e in subsets(indices, 2)]
    visits = 0
    for t1, f1, r1 in fits:
        for t2, f2, r2 in fits:
            if not t2-t1 or not t1-t2 or sq(r1) < sq(r2):
                continue
            direct = sum(r2[i]**2 for i in t1 & t2)
            correction = (f2-f1) * sum(r2[i] for i in t2-t1)
            assert dot(r1, r2) == direct - correction
            visits += 1
    assert visits > 100
    for t, f, r in fits:
        assert sum(r) == 0
        i = max(t, key=lambda j: abs(r[j]))
        _, next_r = fit(t - {i})
        assert sq(next_r) <= sq(r) - r[i]**2
    # Exact score accounting on a masked prefix, with two fitted directions.
    x = (Q(1, 3), Q(1, 2), Q(-1, 2), Q(1, 8), Q(-1, 8))
    fitted = (2, 2, 2, -1, -1)
    resid = (0, 3, -3, 1, -1)
    normal = (7, 5, -1, 0, -2)
    shift, amount = Q(1, 16), Q(1, 24)
    expected_gain = Q(0)
    for sign, prob in ((1, Q(2, 3)), (-1, Q(1, 3))):
        correction = (x[0]-sign+shift)/2
        cmp_point = (sign, correction + 3*amount, correction - 3*amount,
                     amount, -amount)
        assert dot(fitted, sub(cmp_point, x)) == 2*shift
        expected_gain += prob*dot(normal, sub(cmp_point, x))
    assert expected_gain == 2*shift + amount*sq(resid) - dot(resid, x)


def frequency_packing():
    # Last differing scale of every pair of translates, with exact weights.
    size = 7
    scales = [100**(size-i) for i in range(size)]
    translations = []
    for mask in range(1 << size):
        t = sum((Q(1, 10*s) for i, s in enumerate(scales) if mask >> i & 1),
                Q(0))
        translations.append(t)
    for j, t in enumerate(translations):
        for i, prev in enumerate(translations[:j]):
            last = (i ^ j).bit_length()-1
            assert Q(9, 100) <= abs(t-prev)*scales[last] <= Q(11, 100)
    # Here omega is the vector of geometric spikes and the old space is 0.
    # Test injectivity of the labels from the separation argument on grids.
    eps = Q(1, 1000)
    for base in (Q(0), Q(1, 997), Q(1, 100000), Q(1, 10)):
        good = {}
        for mask, offset in enumerate(translations):
            v = scale(base + offset, scales)
            error = tuple(x - floor(x + Q(1, 2)) for x in v)
            exceptional = tuple(i for i, x in enumerate(error) if abs(x) > eps)
            label = tuple((i, (mask >> i) & 1) for i in exceptional)
            assert label not in good
            good[label] = mask
        for k in range(size + 1):
            assert sum(len(label) <= k for label in good) <= sum(
                comb(size, i)*2**i for i in range(k+1))


def ordered_lists():
    # Every nonincreasing schedule, every exception subset on an early prefix.
    # Rows are nonconsecutive original indices to exercise ordered subsequences.
    for n in range(2, 8):
        rows = tuple(i*i + 1 for i in range(n))
        for seq in combinations_with_replacement(range(n), 5):
            j = seq[::-1]
            gaps = [a-b for a, b in zip(j, j[1:])]
            assert sum(gaps) == j[0]-j[-1] and 4*min(gaps) <= n-1
            m = gaps.index(min(gaps))
            lo, hi = j[m+1], j[m]
            for exc in subsets(rows[:lo]):
                retained = tuple(sorted(exc)) + rows[lo:hi+1]
                assert len(retained) == len(exc) + 1 + gaps[m]
                assert retained[-1] == rows[hi]
                for terminal in retained:
                    assert all(r < rows[lo] and r not in exc for r in rows
                               if r < terminal and r not in retained)

    # All four wrong-pattern clauses on two bits leave only their midpoint.
    grid = tuple(Q(i, 8) for i in range(9))
    feasible = [(x, y) for x in grid for y in grid
                if x+y >= 1 and 2-x-y >= 1 and 1-x+y >= 1 and x+1-y >= 1]
    assert feasible == [(Q(1, 2), Q(1, 2))]
    # x+y<=1 and x<=y imply 2x<=1. Thus x<=0 cuts this point.
    assert all(0 < x <= Q(1, 2) and x.denominator > 1 for x, y in feasible)
    # Test arbitrary weak upper bounds, including negatives.
    for b in range(-9, 10):
        for denominator in range(1, 8):
            upper = Q(b, denominator)
            for numerator in range(-40, 41):
                score = Q(numerator, 6)
                if floor(upper) < score <= upper:
                    assert score.denominator != 1


def separation_residual():
    # Seven positive scales, a last pair with nonzero residual, and two
    # masked entries. On every paired domain the best constant fit is 3.
    # All comparisons below use a common denominator for frequencies.
    count = 7
    n = 2*(count+2)
    sizes = [n**(6*(count-i)) for i in range(count)]
    w = tuple(3+sign*s for s in sizes+[1] for sign in (1, -1)) + (99, -101)
    omega = w[:2*count] + (3, 3, 3, 3)
    den = 14*sizes[0]
    shifts = [den//(14*s) for s in sizes]
    times = [sum(v for i,v in enumerate(shifts) if mask >> i & 1)
             for mask in range(1 << count)]
    # At frequency t/den decompose t*omega as 2t*one + den*z + error.
    def decompose(t):
        z = tuple((t*(x-2)+den//2)//den for x in omega)
        error = tuple(t*(x-2)-den*y for x,y in zip(omega,z))
        return z, error

    data = [decompose(t) for t in times]
    seen = 0
    for i,t in enumerate(times):
        z,e = data[i]
        for j,prev in enumerate(times[:i]):
            last = (i ^ j).bit_length()-1
            z0,e0 = data[j]
            # C is the old paired support less the final mask.
            C = range(2*last, n-2)
            row = tuple(w[k]-3 for k in C)
            b2 = sq(row)
            assert sum(row) == 0 and b2 >= 2*n**10
            delta = t-prev
            assert 9**2*den**2 <= 100**2*delta**2*b2 <= 11**2*den**2
            a = tuple(delta*(w[k]-omega[k]) for k in C)
            assert 0 < sq(a) == 2*delta**2
            assert 100**2*n**10*sq(a) <= 11**2*den**2
            # u' = 2*delta - 3*delta in numerator units.
            rhs = tuple(e[k]-e0[k]-delta+den*(z[k]-z0[k]) for k in C)
            assert scale(delta,row) == tuple(x+y for x,y in zip(rhs,a))
            assert scale(delta,row) != rhs
            assert dot(row,rhs)+dot(row,a) == delta*b2
            for k in C:
                if 8*max(abs(e[k]),abs(e0[k])) <= den:
                    assert z[k] == z0[k]
            seen += 1
    assert seen == 8128


def xor_support(rows, indices):
    t = frozenset()
    for j in indices:
        t = t ^ rows[j]
    return t


ROWS = tuple(frozenset(x) for x in ((0, 1, 2, 3), (3, 4, 5, 6), (6, 7, 8, 9)))
N = 10
LONG = frozenset(range(N))
SUB = tuple(subsets(range(len(ROWS))))
NEIGH = {a: frozenset().union(*(ROWS[i] for i in a)) for a in SUB}


@lru_cache(None)
def close(bits):
    # Tiny full search, without the upper size cutoff on row subsets.
    scores = {a: 4*len(NEIGH[a] - bits) - 11*len(a) for a in SUB}
    best = min(scores.values())
    largest = frozenset().union(*(a for a in SUB if scores[a] == best))
    assert scores[largest] == best
    return largest, bits | NEIGH[largest]


def parity_closures():
    for a in SUB:
        assert 8*len(NEIGH[a]) >= 23*len(a)
    states = {close(b) for b in subsets(LONG)}
    for a, coords in states:
        for extra in subsets(set(range(3)) - a):
            if extra:
                assert 4*len(NEIGH[extra] - coords) > 11*len(extra)
                assert len(xor_support(ROWS, extra) - coords) >= max(3, len(extra))
        for b in subsets(coords):
            d, c = close(b)
            assert d <= a and c <= coords
    # Check the assignment law on a genuine nested extension with a 3-row residual.
    base = frozenset({0})
    old, orig = close(base)
    req = frozenset({0, 2, 5, 7, 8})
    new, final = close(req)
    assert not old and new == frozenset(range(3))
    fresh = sorted(final-orig)
    mat = tuple(frozenset(fresh.index(j) for j in ROWS[r]-orig) for r in sorted(new))
    for eps in product((-1, 1), repeat=len(mat)):
        solutions = list(sign_solutions(mat, eps, len(fresh)))
        assert len(solutions) == 2**(len(fresh)-len(mat))
        for col in zip(*solutions):
            assert sum(col) == 0
        for u, v in combinations(zip(*solutions), 2):
            assert dot(u, v) == 0


def sign_solutions(mat, rhs, n):
    for x in product((-1, 1), repeat=n):
        if all(math.prod(x[i] for i in row) == sign for row, sign in zip(mat, rhs)):
            yield x


def partition_functions():
    # Small residual code, including an isolated row and an unconstrained sign.
    mat = tuple(frozenset(i) for i in ((0, 1, 2), (2, 3, 4), (4, 5, 6), (7, 8, 9)))
    n = 11
    full = frozenset(range(len(mat)))
    adjacent = {r: frozenset(s for s in full if mat[s] & mat[r]) for r in full}
    for p in subsets(full):
        assert not p or len(xor_support(mat, p)) >= max(3, len(p))

    def closed(p):
        return frozenset().union(*(adjacent[j] for j in p))

    def connected(p):
        reach = frozenset({min(p)})
        while (closed(reach) & p) != reach:
            reach = closed(reach) & p
        return reach == p

    # t_i = tanh(v_i). Products below are exact after removing cosh factors.
    t = tuple(Q((-1)**i*(i+2), 1024) for i in range(n))
    for rhs in product((-1, 1), repeat=len(mat)):
        def weight(p, omit=-1):
            return (math.prod(rhs[j] for j in p)
                    * math.prod(t[i] for i in xor_support(mat, p) if i != omit))

        direct = {a: sum(weight(p) for p in subsets(a)) for a in subsets(full)}
        polymers = [p for p in subsets(full) if p and connected(p)]
        for a in subsets(full):
            for j in a:
                left = direct[a-{j}]
                right = sum(weight(p)*direct[a-closed(p)] for p in polymers
                            if j in p and p <= a)
                assert direct[a] == left + right and abs(right) <= left/2
        X = list(sign_solutions(mat, rhs, n))
        W = [math.prod(1+t[i]*x[i] for i in range(n)) for x in X]
        den = sum(W)
        assert den == direct[full]*len(X)
        U = [dot(col, W)/den for col in zip(*X)]
        for i in range(n):
            d = sum(weight(p, i)*direct[full-closed(p)] for p in polymers
                    if i in xor_support(mat, p))
            assert U[i] == t[i]+(1-t[i]**2)*d/direct[full]
        # In this finite example test both matrix norm estimates directly.
        for i in range(n):
            dev = 0
            for j in range(n):
                covariance = sum(w*x[i]*x[j] for w, x in zip(W, X))/den - U[i]*U[j]
                dev += abs(covariance-int(i == j))
            assert dev < Q(1, 4)

    # Compare the marked characteristic-function integral for the window to direct sums.
    z = [0.08*(-1)**(i//2) for i in range(n)]
    b = [(-1)**i/sqrt(n) for i in range(n)]
    points = [(float(w/den), dot(z, [float(r-m) for r, m in zip(x, U)]),
               dot(b, [float(r-m) for r, m in zip(x, U)])) for w, x in zip(W, X)]
    a, mu = 1.23, 0.32
    for mark in (False, True):
        ref = fsum(prob*exp(-((y-mu)/a)**2/2)*(v if mark else 1)
                   for prob, y, v in points)
        def integrand(s):
            return exp(-a*a*s*s/2)*fsum(prob*math.cos(s*(y-mu))*(v if mark else 1)
                                        for prob, y, v in points)
        est = a/math.sqrt(2*math.pi)*0.02*fsum(integrand(i*0.02) for i in range(-500,501))
        assert abs(ref-est) < 2e-12


def score_window():
    # Exact grouping by counts, evaluated in floating point. The independent
    # example has 2^2048 sign strings. Constants here test the formulas, not the
    # small parameter choices in the asymptotic proof.
    n, c = 2048, 0.125
    delta = c/4
    # All signs here, so the covariance lower bound can use 3/4.
    kappa = 0.75
    nn = n//2
    root = sqrt(n)
    a = 3.0

    @lru_cache(None)
    def counts(mean):
        p = (1+mean)/2
        vals = [(2*k-nn, exp(math.lgamma(nn+1)-math.lgamma(k+1)
                             -math.lgamma(nn-k+1)+k*log(p)+(nn-k)*log(1-p)))
                for k in range(nn+1) if abs(2*k-nn-nn*mean) < 12*sqrt(nn)]
        assert abs(fsum(v for k, v in vals)-1) < 5e-11
        return vals

    errors = []
    for bias in (0.0, 0.02, 0.12):
        Z = bias*root
        for alpha in (-1.0, -0.8, 0.0, 0.8, 1.0):
            orth = sqrt(1-alpha*alpha)
            b0, b1 = (alpha+orth)/root, (alpha-orth)/root
            if Z <= a:
                m0, m1, mu = bias+delta*b0, bias+delta*b1, 0.0
            else:
                tilt = delta/root if orth else 0
                m0, m1 = bias+tilt, bias-tilt
                mu = kappa*delta*a/16*((alpha > 0)-(alpha < 0))
            assert abs(nn*bias*(m0+m1-2*bias)) <= delta*a + 1e-12
            cov = nn*bias*((1-m0*m0)*b0 + (1-m1*m1)*b1)
            var = nn*bias*bias*(2-m0*m0-m1*m1)
            D = a*a+var
            predicted = nn*((m0-bias)*b0+(m1-bias)*b1)+mu*cov/D
            total, score, joint = 0.0, 0.0, 0.0
            for x, px in counts(m0):
                for y, py in counts(m1):
                    centered = bias*(x+y-nn*(m0+m1))
                    test = b0*(x-nn*bias)+b1*(y-nn*bias)
                    mass = px*py*exp(-0.5*((centered-mu)/a)**2)
                    total += mass
                    score += mass*test
                    if abs(bias*(x+y-n*bias)) <= 3*a and test >= 1/n:
                        joint += px*py
            assert abs(total-a/sqrt(D)*exp(-mu*mu/(2*D))) < 0.002
            errors.append(abs(score/total-predicted))
            assert score/total > 0 and joint > 1/n**2
    assert max(errors) < 0.01


def prefix_multipliers():
    # The prefix bounds hold for arbitrary nonnegative multipliers. Include
    # tails with several coefficients removed together, plateaux and huge gaps.
    c = Q(1, 128)
    w = [Q((-1)**i * 2**j, 3**(i % 3)) for i, j in
         enumerate((92, 0, 8, 0, 91, 70, 18, 4, 50, 45, 45, 2, 0, 4, 1))]
    w[10] = -w[9]
    w[3] = Q(0)
    z = [c*Q((i % 7)-3, 3) for i in range(len(w))]
    trace, picked = [], []
    rest = set(range(len(w)))
    while rest:
        j = max(rest, key=lambda k: abs(w[k]))
        if w[j] == 0:
            break
        trace.append(rest.copy())
        picked.append(j)
        rest.remove(j)
        rest -= {0:{1, 2}, 8:{3, 7}, 9:{12}}.get(j, set())
    cases = set()
    for factor in (Q(0), Q(1, 100), Q(1, 2), Q(7), Q(129), Q(50000)):
        V, load = [Q(0)]*len(w), [Q(0)]*len(w)
        P, G, last = Q(0), Q(0), Q(0)
        for i, (indices, top) in enumerate(zip(trace, picked)):
            W = abs(w[top])
            beta = W*factor*Q(i+1, 2)
            lam = (1/W-last if P < 1 else Q(0))
            last = 1/W
            if beta:
                lam = min(lam, (1-P)/beta)
            assert lam >= 0
            P += lam*beta
            for j in indices:
                d = abs(w[j])/c + beta
                h = w[j]-beta*z[j]
                best = (max(-4*c, min(4*c, w[j]/beta)) if beta else
                        (4*c if w[j] > 0 else -4*c))
                gain = h*(best-z[j])-beta*(best-z[j])**2/2
                assert gain >= 0 and 2*d*gain >= h*h
                assert gain >= c*abs(w[j])-Q(3, 2)*c*c*beta
                V[j] += lam*h
                G += lam*gain
                load[j] += abs(w[j])*lam
        assert P <= 1 and max(load) <= 1
        cases.add(P == 1)
        if P < 1:
            assert all(load[j] == 1 for j in picked)
            assert G >= len(picked)*(c-Q(3,2)*c*c)
        assert sq(V) <= 4*G/c
    assert len(cases) == 2

    # Verify constrained maximization via the dual on a rational example with
    # active and inactive box constraints at an active Euclidean ball.
    a, beta = [Q(10), Q(-5), Q(1), Q(0)], Q(2)
    optimal = [Q(2), Q(-2), Q(1, 2), Q(0)]
    radius2 = sq(optimal)
    dual = beta*radius2/2+sum(t*x-beta*x*x/2 for t, x in zip(a, optimal))
    assert dual == dot(a, optimal)
    for x in product([Q(i,2) for i in range(-4,5)], repeat=4):
        if sq(x) <= radius2:
            assert dot(a,x) <= dual

    # Constants suffice for both branches of the prefix comparison.
    for d in (128, 10**5, 10**15):
        c = Q(1,d)
        for L in (2, 123, 10**8):
            A2 = 177*L
            q = ceil(100*A2/(c*c))
            T = 201*L
            B = 100*(q+A2+T)
            assert B >= 10*c*c*q
            assert B >= 8*(T+Q(A2,2))
            assert min(Q(B,8), q*c/2) > 4*A2/c


def rank(columns):
    basis = {}
    for col in columns:
        v = list(map(Q, col))
        for i in range(len(v)):
            if not v[i]:
                continue
            if i not in basis:
                basis[i] = [x/v[i] for x in v]
                break
            v = [x-v[i]*y for x, y in zip(v, basis[i])]
    return len(basis)


def check_bases():
    # Test all rank patterns from two-dimensional binary columns of length six.
    # Indices distinguish repeated columns.
    cases = 0
    columns = ((0,0), (0,1), (1,0), (1,1))
    for vecs in combinations_with_replacement(columns, 6):
        all_cols = frozenset(range(len(vecs)))
        ranks = {s: rank([vecs[i] for i in s]) for s in subsets(all_cols)}

        @lru_cache(None)
        def has_bases(rem, p, count):
            if not count:
                return True
            return any(ranks[b] == p and has_bases(rem-b, p, count-1)
                       for b in map(frozenset, combinations(rem,p)))

        for k in (1,2,3,4):
            active = all_cols
            while True:
                p = ranks[active]
                violating = [s for s in subsets(active)
                             if len(active-s) < k*(p-ranks[s])]
                assert bool(violating) != has_bases(active, p, k)
                if not violating:
                    break
                active = max(violating, key=len)
                assert len(all_cols-active) <= k*(ranks[all_cols]-ranks[active])
            cases += 1
    assert cases == 336


def sinc(t):
    return 1 if t == 0 else math.sin(t)/t


def basis_fourier_bounds():
    # Two-row matrix with multiple disjoint bases, some non-unimodular.
    bases = (((2,0),(1,2)), ((3,2),(0,1)), ((2,1),(3,3)),
             ((1,0),(0,1)), ((-2,2),(3,2)), ((1,1),(3,0)))
    assert all(rank(s) == 2 for s in bases)
    c = 0.23

    # Hölder estimate for finite frequency windows with marked bases removed.
    frequencies = [v for v in product(range(-6,7), repeat=2) if v != (0,0)]
    def g(j):
        # An elementary majorant for the shifted sinc, at all |t| <= 1.
        if not j:
            return 1.0
        t = (math.pi*abs(j)-1)*c/2
        return max(sinc(t),1/math.pi) if t < math.pi else 1/t
    for groups in (bases, bases[1:], bases[3:]):
        h = len(groups)
        factors = []
        for pair in groups:
            images = [tuple(dot(k,v) for v in pair) for k in frequencies]
            assert len(set(images)) == len(images) and (0,0) not in images
            factors.append([g(x)*g(y) for x,y in images])
        actual = fsum(math.prod(vals) for vals in zip(*factors))
        holder = math.prod(fsum(x**h for x in a)**(1/h) for a in factors)
        assert actual <= holder + 1e-12
        limit = fsum(g(j)**h for j in range(-36,37))**2-1
        assert holder <= limit + 1e-10
    # Verify a sum of squared envelopes and its simple tail bound.
    partial = 2*fsum(g(j)**2 for j in range(1,2001))
    assert partial+2*(2/(c*(math.pi-1)))**2/2000 < 40

    # A one-row example with 48 continuous signs. Compute the normalization,
    # a marked linear expectation and the distance from the integer fiber
    # through finite Fejer coefficients and the product characteristic function.
    d = (1,2,1,3)*12
    means = tuple(((j % 5)-2)*0.03 for j in range(len(d)))
    z = tuple(((-1)**i)*0.04 for i in range(len(d)))
    s = 0.75
    def coefficient(k, t=0.0, marked=False):
        phase = math.pi*k*sum(a*(1+u) for a,u in zip(d,means))
        val = cmath.exp(1j*phase)
        for i,(a,r) in enumerate(zip(d,z)):
            arg = (math.pi*k*a+t*r)*c/2
            if marked and i == 0:
                # E[xi_i exp(i*theta*xi_i)] for xi_i uniform and centered.
                deriv = ((arg*math.cos(arg)-math.sin(arg))/(arg*arg)
                         if abs(arg) > 1e-5 else -arg/3)
                val *= -1j*(c/2)*deriv
            else:
                val *= sinc(arg)
        return val
    def fejer(n, shift=0, t=0.0, marked=False):
        return sum((1-abs(k)/n)*coefficient(k+shift,t,marked)
                   for k in range(1-n,n))
    errors = []
    for n in (2,4,8,16,32,64,128):
        den = fejer(n)
        assert den.real > 0.95 and abs(den.imag) < 1e-12
        err = 1-(fejer(n,1)/den).real
        assert err >= -1e-12
        errors.append(err)
        for mark in (False,True):
            assert abs(fejer(n,0,s,mark)/den-coefficient(0,s,mark)) < 0.003
    assert all(x > y for x,y in zip(errors, errors[1:])) and errors[-1] < 0.01
    # For a small matrix, compare the kernel expression to integration in x.
    # Product midpoint quadrature for two independently uniform intervals.
    def kernel(n, theta):
        return abs(sum(cmath.exp(2j*math.pi*j*theta) for j in range(n)))**2/n
    S = 180
    t = [(j+0.5)*c/S-c/2 for j in range(S)]
    observed = fsum(kernel(4,(1.25+x+2*y)/2) for x in t for y in t)/(S*S)
    predicted = fsum((1-abs(j)/4)*math.cos(math.pi*j*1.25)*sinc(math.pi*j*c/2)
                     *sinc(math.pi*j*c) for j in range(-3,4))
    assert abs(observed-predicted) < 3e-5


def DAG_example():
    # K4 stable-set relaxation. All four triangle cuts are effective. The last
    # cut uses all four of them. Chase every possible violation on a rational grid.
    ids = tuple(range(4))
    pairs = list(combinations(ids,2))
    triples = list(combinations(ids,3))
    normals = [tuple(int(i in t) for i in ids) for t in triples] + [(1,1,1,1)]
    parents = [() for _ in triples]+[ids]
    effective = set()
    paths = 0
    for x in product([Q(i,6) for i in range(7)], repeat=4):
        if any(x[i]+x[j] > 1 for i,j in pairs):
            continue
        lhs = [dot(v,x) for v in normals]
        for i,t in enumerate(triples):
            assert lhs[i] == sum(x[a]+x[b] for a,b in combinations(t,2))/2
            assert lhs[i] <= Q(3,2)
        assert lhs[-1] == sum(lhs[:4])/3
        if all(y <= 1 for y in lhs[:4]):
            assert lhs[-1] <= Q(4,3)
        bad = {i for i,y in enumerate(lhs) if y>1}
        if bad:
            effective.add(min(bad))
        for j in bad:
            stack = [j]
            while stack:
                cur = stack.pop()
                prev = bad.intersection(parents[cur])
                if prev:
                    stack.extend(prev)
                else:
                    assert lhs[cur].denominator != 1
                    if lhs[j].denominator == 1:
                        assert cur < j
                        paths += 1
    assert effective == set(range(5)) and paths >= 4


def check_common_space():
    # Common sum and signed sum. P averages within each block. Construct all
    # sparse extensions by the block formula for an orthogonal projection, with exact arithmetic.
    size = 8
    n = 2*size
    D = [[1]*n, [1]*size+[-1]*size]
    base = [Q(1,2)]*n
    targets = tuple(dot(v,base) for v in D)
    assert targets == (8,0)
    cloud = []
    for h in (0,1,2):
        for I in combinations(range(n), h):
            for w in product((-1,1),repeat=h):
                # Solve the at-most-two dimensional compression.
                if h == 0:
                    r = []
                elif h == 1 or I[0]//size != I[1]//size:
                    r = [Q(x*size, size-1) for x in w]
                else:
                    r = [x+Q(sum(w), size-2) for x in w]
                embed = [Q(0)]*n
                for j,m in zip(I,r):
                    embed[j] = m
                delta = [x-sum(dot(d,embed)*d[i]/n for d in D)
                         for i,x in enumerate(embed)]
                assert tuple(delta[i] for i in I) == w
                assert all(dot(row,delta) == 0 for row in D)
                assert all(abs(x) <= 1 for x in delta) and sq(delta) <= 16*h
                point = tuple((1+x)/2 for x in delta)
                assert tuple(dot(d,point) for d in D) == targets
                cloud.append(point)
    # Sparse changes vary from row to row while all maxima stay integral.
    for i,j in ((0,1),(3,12),(9,15)):
        assert all(any((p[i],p[j]) == pat for p in cloud)
                   for pat in product((0,1),repeat=2))
        for a,b in ((-1,8),(7,-3),(13,13)):
            direction = [12*u-7*v+a*(l == i)+b*(l == j)
                         for l,(u,v) in enumerate(zip(*D))]
            assert max(dot(direction,x) for x in cloud) == 96+max(a,0)+max(b,0)
    # Covolume after deleting a coordinate, including very large coefficients.
    for u,v in (([1,2,3,4],[2,3,1,0]), ([10**50,2,4,5],[3,0,4,8])):
        a,b,d = sq(u),dot(u,v),sq(v)
        det = a*d-b*b
        for i in range(len(u)):
            Pii = Q(d*u[i]**2-2*b*u[i]*v[i]+a*v[i]**2,det)
            x,y = u[:i]+u[i+1:],v[:i]+v[i+1:]
            assert sq(x)*sq(y)-dot(x,y)**2 == (1-Pii)*det


def adaptive_queries_and_moments():
    # Finite control with a GLOBAL solution law on a satisfiable path.
    # Group the same solutions by two adaptive transcripts in either order.
    # This checks the tower identities on this law, not the existence of a
    # joint law on a contradictory instance.
    mat = ((0,1,2),(2,3,4),(4,5,6))
    sol = list(sign_solutions(mat,(-1,1,-1),7))
    assert len(sol) == 16
    weights = (2,-1,4,30,-7,1,10)
    def mean(a):
        return Q(sum(a),len(a))

    def statistics(S):
        X = [dot(x,weights) for x in S]
        g = mean(X)
        variance = mean([(x-g)**2 for x in X])
        reps = {}
        fixed = 0
        for j,col in enumerate(zip(*S)):
            if len(set(col)) == 1:
                fixed += col[0]*weights[j]
                continue
            key = tuple(col[0]*x for x in col)
            reps[key] = reps.get(key,0) + col[0]*weights[j]
        assert fixed == g and sq(tuple(reps.values())) == variance
        return g,variance

    def ask(x, choices):
        # A deterministic adaptive transcript for a fixed compatible sign tuple.
        a,b,c = choices
        j = b if x[a] > 0 else c
        return (a,x[a]),(j,x[j])

    def run(A,B):
        out = {}
        first = {ask(x,A) for x in sol}
        for t in first:
            T = [x for x in sol if ask(x,A) == t]
            g,variance = statistics(T)
            second = {ask(x,B) for x in T}
            v2, g2 = 0,0
            for u in second:
                U = [x for x in T if ask(x,B) == u]
                p1,p2 = Q(len(T),len(sol)),Q(len(U),len(T))
                z,d = statistics(U)
                g2 += p2*z
                v2 += p2*((z-g)**2+d)
                out[(t,u)] = p1*p2
                assert out[(t,u)] == Q(len(U),len(sol))
            assert g2 == g and v2 == variance
        assert sum(out.values()) == 1
        return out
    A,B = (0,3,6),(6,0,5)
    forward = run(A,B)
    backward = {(t,u): mass for (u,t),mass in run(B,A).items()}
    assert forward == backward and len(forward) > 1

    # Single-color polynomial test. Verify its norm, score and moment bound for
    # a conditional partition.
    for coeffs in ((1,1,1,1,1,1,1,1),(2,5,-3,7,2,1,-1,2)):
        signs = list(product((-1,1), repeat=len(coeffs)))
        values = [dot(coeffs,x) for x in signs]
        M = [mean([y**j for y in values]) for j in range(17)]
        for a in (1,2,3,4):
            norm = sqrt(M[2*a])
            normprev = sqrt(M[2*a-2])
            P = [(y**a/norm+y**(a-1)/normprev)/sqrt(2) for y in values]
            assert abs(fsum(p*p for p in P)/len(signs)-1) < 1e-12
            score = fsum(p*p*y for p,y in zip(P,values))/len(P)
            assert abs(score-sqrt(M[2*a]/M[2*a-2])) < 1e-11
            assert M[2*a]**(1/a) <= score*score+1e-9
            for first in (-1,1):
                pairs = [(p,y) for p,y,x in zip(P,values,signs) if x[0]==first]
                m = len(pairs)
                g = fsum(y for p,y in pairs)/m
                a2 = fsum(p*p for p,y in pairs)/m
                b2 = sqrt(fsum(p**4 for p,y in pairs)/m)
                lhs = abs(fsum(p*p*(y-g) for p,y in pairs)/m)
                for r in (2,4,8):
                    rhs = (fsum((y-g)**(2*r) for p,y in pairs)/m)**(1/(2*r))
                    rhs *= a2**(1-1/r)*b2**(1/r)
                    assert lhs <= rhs+1e-10


def inconsistent_local_queries():
    # The ten stars of the Petersen graph give triple equations. Their
    # signs multiply to -1, although every variable occurs twice. On sets
    # of at most four variables impose the visible one- and two-row sums.
    # This finite test checks projection and adaptive sampling directly.
    cycle = [(i, (i+1) % 5) for i in range(5)]
    star = [(i+5, (i+2) % 5+5) for i in range(5)]
    edges = cycle + star + [(i, i+5) for i in range(5)]
    rows = [frozenset(i for i, e in enumerate(edges) if v in e) for v in range(10)]
    rhs = (-1,) + (1,)*9
    assert all(len(r) == 3 for r in rows)
    assert not xor_support(rows, range(10)) and math.prod(rhs) == -1
    relations = [(xor_support(rows, a), math.prod(rhs[i] for i in a))
                 for a in subsets(range(10), 2) if a]
    laws = {}
    for t in subsets(range(15), 4):
        visible = [(r, b) for r, b in relations if r <= t]
        assignments = []
        for signs in product((-1, 1), repeat=len(t)):
            x = dict(zip(sorted(t), signs))
            if all(math.prod(x[i] for i in r) == b for r, b in visible):
                assignments.append(frozenset(x.items()))
        assert assignments
        laws[t] = assignments
        for j in t:
            counts = {x: 0 for x in laws[t-{j}]}
            for x in assignments:
                counts[frozenset((i, a) for i, a in x if i != j)] += 1
            assert len(set(counts.values())) == 1
    assert len(laws) == 1941 and all(len(laws[r]) == 4 for r in rows)

    # The two procedures can ask the same edge, or reveal a parity that
    # fixes the final answer. Each uses only its own first sign to branch.
    def run(first, second):
        joint = {}

        def extend(transcript, x, mass):
            step = len(transcript)
            if step == 4:
                t = frozenset(dict(x))
                assert mass == Q(1, len(laws[t]))
                joint[transcript[:2], transcript[2:]] = mass
                return
            rule = first if step < 2 else second
            j = rule[0] if step % 2 == 0 else rule[1 if transcript[-1][1] > 0 else 2]
            t = frozenset(dict(x)) | {j}
            children = [y for y in laws[t] if x <= y]
            assert children
            for y in children:
                extend(transcript+((j, dict(y)[j]),), y, mass/len(children))

        extend((), frozenset(), Q(1))
        assert sum(joint.values()) == 1
        return joint

    a, b = (0, 4, 10), (1, 10, 12)
    forward = run(a, b)
    reverse = {(u, t): p for (t, u), p in run(b, a).items()}
    assert forward == reverse and set(forward.values()) == {Q(1, 8), Q(1, 16)}


def input_parameters():
    # The parity opposite to a clause's unique bad pattern satisfies it.
    for bad in product((-1,1),repeat=3):
        patterns = [x for x in product((-1,1),repeat=3)
                    if math.prod(x) == -math.prod(bad)]
        assert len(patterns) == 4 and bad not in patterns
        assert all(sum(col) == 0 for col in zip(*patterns))
    h, gamma = Q(7,4), Q(15,8)
    assert gamma-h == 3-1-gamma == Q(1,8)
    assert 2*h-3 == Q(1,2)
    assert 2*Q(7,8)**8 < 1
    assert Q(13) < (4-Q(1,4))**2
    assert 14-4 == 10 and 2*8-14 == 2


def graph_parameters():
    # Inner comparison and count. Exponents are kept as exact decimals.
    step, cap, outer = map(Q, ("0.125", "0.990", "1.115"))
    dim, lev, active = map(Q, ("0.125", "0.840", "0.180"))
    deleted, exc, exact = map(Q, ("0.980", "0.991", "0.993"))
    central, theta, lam = map(Q, ("0.065", "0.255", "0.270"))
    sigma, scale = Q("0.190"), Q("0.280")
    assert exact/2 == Q("0.4965") > Q("0.49") > scale > lam
    assert floor(4/(exact/2-scale)) == 18
    assert 4+18*scale == Q("9.04") and 4+19*scale < 10
    assert 4+18*scale+lam < 10 and exact-exc == Q("0.002")
    assert Q(1, 2) < Q(2, 3) and 3*Q(5, 6)-1 == Q(3, 2)
    assert 9 > Q("8.7") and Q("8.7")-Q("8.5") == Q("0.2")
    assert 1+14/(Q("8.5")-8) == 29
    assert Q(15, 10**6) < Q(1, 64) and Q(1, 64)+Q(1, 4*10**6) < Q(1, 32)
    assert dim+lev == Q("0.965") < deleted < cap < exc < exact
    assert step < active and lev/2-active == Q("0.240")
    assert step+cap == outer and outer-10 < cap
    assert 1+outer == Q("2.115") and 1+outer-Q("2.11") == Q("0.005")
    assert 2*(sigma-step) == 2*(theta-sigma) == 2*central == Q("0.130")
    assert 2*central-dim == Q("0.005")
    assert lam > theta and 2*lam == Q("0.540")
    assert min(lev/2-theta, exact/2-lam) == Q("0.165") > 0
    assert lev/2 == Q("0.420") and lev/2-central == Q("0.355")
    assert lev/2-3*central == Q("0.225") > Q("0.220") > sigma
    assert lev/2-2*central == Q("0.290")
    # The smaller interval and the finite-width alternative in Lemmas 18, 21, 22.
    assert Q("1.105")-Q("0.985") == Q("0.120") < dim
    assert 1+Q("1.105") == Q("2.105") < Q("2.11")
    assert 2*(Q("0.186")-Q("0.120")) == Q("0.132") > dim
    assert 2*(theta-Q("0.186")) == Q("0.138") > dim
    # Logarithmic powers in N_*, E_*, Q, K and B, respectively.
    n_loss, e_loss, picks, drops, cost = 29, 9, 9, 10, 20
    assert outer-cap == dim and picks+drops+1+e_loss == n_loss
    assert 2*6-2*2 == 8 < e_loss and 2*6-picks < e_loss
    assert cost+n_loss == 49 and drops > picks and 2*2 < picks
    assert 7 > 6 > 5 and 2*5 > picks
    assert cost > 16 > 2*7 > 8
    # If the index difference is below floor(x), the closed interval
    # includes the final row. The strict exception bound is < x.
    for x in (Q(1), Q(3, 2), Q(12), Q(499, 5)):
        exceptions = ceil(x)-1
        last_gap = floor(x)-1
        assert exceptions < x and last_gap+1 <= x
        assert exceptions+(last_gap+1) <= floor(4*x)
    # Choose n a perfect 1000th power so the powers and floors are exact.
    # L >= 2 suffices once each floor keeps at least half of its argument.
    for root in (2, 3, 5):
        n = root**1000
        x, y = root**990, root**125
        assert x**100 == n**99 and y**8 == n
        assert (x//2)*(y//2)*2**n_loss > root**1115


def graph_closures():
    # Local fragment of a 14-regular graph. The exterior endpoints of
    # the stubs play no role in the fragment.
    vs = frozenset(range(5))
    edges = list(combinations(sorted(vs), 2))
    for i in vs:
        edges += [(i, 5 + i * 10 + j) for j in range(10)]
    whole = frozenset(range(len(edges)))
    star = [frozenset(j for j, e in enumerate(edges) if i in e) for i in vs]
    assert all(len(s) == 14 for s in star)
    neighbors = {u: frozenset().union(*(star[i] for i in u)) for u in subsets(vs)}
    assert all(len(neighbors[u]) >= 10 * len(u) for u in neighbors)

    def close(b, h):
        vals = {u: len(n - b) - h * len(u) for u, n in neighbors.items()}
        m = min(vals.values())
        v = frozenset().union(*(u for u in vals if vals[u] == m))
        assert vals[v] == m
        c = neighbors[v] | b
        assert len(v) <= len(b)
        for w in neighbors:
            if w and not w & v:
                assert len(neighbors[w] - c) > h * len(w)
                odd = frozenset()
                for i in w:
                    odd ^= star[i] - c
                assert len(odd) > 2 * len(w)
        return c, v

    rng = Random(178)
    for _ in range(50):
        order = list(sorted(whole))
        rng.shuffle(order)
        request = frozenset(order[:rng.randrange(13)])
        c, v = close(request, 9)
        c2, v2 = close(c | frozenset(order[13:16]), Q(17, 2))
        assert c <= c2 and v <= v2
        assert close(c2, 8) == (c2, v2)
        rng.shuffle(order)
        left, right = c, c2
        for i in range(6):
            if right == whole:
                break
            p = next(e for e in order if e not in left)
            q = next(e for e in order if e not in right)
            left, _ = close(left | {p}, 8)
            right, _ = close(right | {q}, 8)
            assert left <= right
            assert len(right - c2) <= 29 * (i + 1)

    # Two nested odd-parity conditions. Check conditional pairwise moments
    # and uniform extension counts directly, including a mixed right side.
    for s, t in product((-1, 1), repeat=2):
        groups = {}
        for x in product((-1, 1), repeat=10):
            if x[0]*x[1]*x[2]*x[3]*x[4] != s:
                continue
            if x[3]*x[4]*x[5]*x[6]*x[7]*x[8]*x[9] != t:
                continue
            groups.setdefault(x[:5], []).append(x[5:])
        assert len(groups) == 16
        for z in groups.values():
            assert len(z) == 16
            assert all(sum(a[i] for a in z) == 0 for i in range(5))
            for i, j in combinations(range(5), 2):
                assert sum(a[i]*a[j] for a in z) == 0


def vec(v):
    return tuple(map(Q, v))


def rational_dot(x, y):
    assert len(x) == len(y)
    return sum((a*b for a, b in zip(x, y)), Q(0))


def restrict(v, coords):
    return tuple(v[i] for i in coords)


def residual(v, rows):
    orth = []
    for row in rows:
        w = row
        for a in orth:
            w = sub(w, scale(rational_dot(w, a) / rational_dot(a, a), a))
        if rational_dot(w, w):
            orth.append(w)
            v = sub(v, scale(rational_dot(v, w) / rational_dot(w, w), w))
    return v


def determinant(a):
    if not a:
        return Q(1)
    return sum(((-1)**i * c * determinant([r[:i]+r[i+1:] for r in a[1:]])
                for i, c in enumerate(a[0])), Q(0))


def gram(rows):
    return [[rational_dot(a, b) for a in rows] for b in rows]


def graph_lattices():
    # Cauchy-Binet, the determinant loss in a deletion, and a volume loss
    # on a dependent adjunction after columns disappear.
    rows = [vec([1, 1, 2, 2, 1, 1, 1, 1]),
            vec([0, 1, 0, 1, 1, 2, 2, 3]),
            vec([1, 0, 0, 1, 1, 0, 2, 1])]
    j = len(rows)
    n = len(rows[0])
    g = determinant(gram(rows))
    minors = [determinant([restrict(r, a) for r in rows])
              for a in combinations(range(n), j)]
    assert g == sum(x*x for x in minors) and g >= 1
    leverages = []
    for i in range(n):
        e = vec([int(i == k) for k in range(n)])
        p = sub(e, residual(e, rows))
        eta = rational_dot(p, p)
        leverages.append(eta)
        reduced = [r[:i]+r[i+1:] for r in rows]
        assert determinant(gram(reduced)) == (1-eta)*g
    assert sum(leverages) == j
    assert g * max(leverages)**j >= 1
    big = 10**80
    old = vec([2*big, 2*big+2, 2*big+4, 2*big+6, 1])
    new = vec([big, big+1, big+2, big+3, 1])
    assert determinant(gram([old, new])) > 0
    assert old[:-1] == scale(2, new[:-1])
    assert 4 * rational_dot(new[:-1], new[:-1]) == rational_dot(old[:-1], old[:-1])
    # Low leverage alone can leave a parity obstruction after deletion.
    for n in (4, 8, 12):
        w = vec([2]*(n-1)+[1])
        target = Q(n-1)
        assert all((target - x) % 2 == 0 for x in (1,))
        assert (target - 0) % 2 != 0
        assert sum(w[:-1]) / 2 == target
        assert rational_dot(w, vec([Q(1, 2)]*(n-1)+[0])) == target
        assert Q(4, rational_dot(w, w)) <= Q(2, n)


def moving_prefixes():
    # Exercise arbitrary coefficient ratios, multiple deleted columns,
    # moving prefixes, the energy charge and the inner product identity.
    rng = Random(20261231)
    n = 21
    fixed = [vec([1]*n), vec([i % 3 - 1 for i in range(n)])]
    order_space = list(range(n))
    for trial in range(8):
        a = vec([rng.randrange(-7, 8) * 10**rng.choice([0, 1, 30, 150])
                 for i in range(n)])
        order = []
        left = order_space[:]
        while left:
            r = residual(restrict(a, left), [restrict(v, left) for v in fixed])
            order.append(left.pop(max(range(len(left)), key=lambda i: abs(r[i]))))
        span = list(fixed)
        lastsets = [set(order) for _ in range(6)]
        lastnorms = [None]*6
        deleted = set()
        for stage in range(4):
            elig = [i for i in order if i not in deleted]
            g = vec([rng.choice((-1, 1)) for _ in range(n)])
            vs = []
            for i in range(6):
                t = sorted(elig[i:])
                assert set(t) <= lastsets[i]
                lastsets[i] = set(t)
                ar = restrict(a, t)
                m = [restrict(row, t) for row in span]
                v = residual(ar, m)
                v2 = residual(ar, m+[restrict(g, t)])
                assert rational_dot(v, v)-rational_dot(v2, v2) >= rational_dot(v, restrict(g, t))**2 / rational_dot(g, g)
                if lastnorms[i] is not None:
                    assert rational_dot(v, v) <= lastnorms[i]
                lastnorms[i] = rational_dot(v, v)
                padded = [Q(0)]*n
                for j, c in zip(t, v):
                    padded[j] = c
                for prev in vs:
                    assert rational_dot(prev, padded) == rational_dot(padded, padded)
                vs.append(padded)
            span.append(g)
            deleted.update((elig[stage], elig[-1]))

    # Exact matching on two positions, preserving one equation and
    # perturbing a second within a tolerance. Check the score identity.
    u = vec([1]*12)
    d = vec([1,-1]*6)
    w = vec([7,1,9,3,0,1,-4,6,8,4,9,2])
    t = list(range(2, 12))
    m = [restrict(v, t) for v in (u, d)]
    v = residual(restrict(w, t), m)
    beta = rational_dot(restrict(w, t), m[1])/rational_dot(m[1], m[1])
    x = vec([Q(1, 3), -Q(1, 3)] + [Q(i % 3 - 1, 8) for i in range(10)])
    shift = Q(1, 100)
    z = Q(1, 30)
    avg = Q(0)
    for pattern in product((-1, 1), repeat=2):
        mass = (1+pattern[0]*x[0])*(1+pattern[1]*x[1])/4
        alpha = (rational_dot(u, x) - sum(pattern))/10
        gamma = (rational_dot(d, x) + shift - pattern[0] + pattern[1])/10
        y = pattern + tuple(alpha + gamma*k + z*q for k, q in zip(m[1], v))
        assert rational_dot(u, x) == rational_dot(u, y)
        assert rational_dot(d, y)-rational_dot(d, x) == shift
        avg += mass*rational_dot(w, y)
    assert avg-rational_dot(w, x) == shift*beta + z*rational_dot(v, v)-rational_dot(v, restrict(x, t))


def folded_integrals():
    # Unimodularity is unnecessary in the Holder estimate. Here the
    # disjoint minors have different determinants and some exceed one.
    bases = [(1, 1, 1, -1), (2, 0, 1, 1), (1, 1, 0, 3),
             (1, 0, 0, 1), (2, 1, 1, -1), (1, 2, 3, 1)]
    h = len(bases)
    m = 19
    def g(j):
        return abs(sinc(pi*j*0.43))
    total = 0.0
    for a, b in product(range(-m, m+1), repeat=2):
        if not (a or b):
            continue
        term = 1.0
        for x, y, z, t in bases:
            assert x*t != y*z
            term *= g(x*a+y*b)*g(z*a+t*b)
        total += term
    bound = (1+fsum(2*g(i)**h for i in range(1, 6*m+1)))**2-1
    assert 0 < total < bound

    # Fold one period only after including the discrete centering, the
    # continuous phase, and the translated Gaussian. The old row is all
    # ones, with integral bit score 3 at the mean. The new row has odd sum.
    c, t0, eps = 0.38, 0.37, 0.11
    means = (0.30, 0.27, 0.10, 0.08)
    mu = 0.25
    assert abs(mu + sum(means) - 1) < 1e-14
    other = (1, -1, 1, 0)
    cexp = cmath.exp
    for ins in (0,1):
        for j in range(-4, 5):
            a = t0+pi*j
            shifted = exp(-eps**2*a*a/2)
            phase = cexp(1j*pi*j*(1-mu))
            centered = (cos(t0)+1j*mu*sin(t0))*cexp(-1j*t0*mu)
            if j == 1:
                assert abs(phase.imag) > 0.5
            direct = folded = 0j
            for k in range(-6,7):
                # One whole-lattice phase in the exact restriction equals
                # the discrete phase times the complementary-row phase.
                full_phase = cexp(1j*pi*fsum((j+k*w)*(1+u)
                                             for w, u in zip(other, means)))
                new_phase = cexp(1j*pi*k*fsum(w*(1+u) for w, u in zip(other, means)))
                assert abs(full_phase-phase*new_phase) < 5e-14
                def term(h):
                    val = fsum(0.5*(1+mu*x)*cos(a*(x-mu)) for x in (-1,1))
                    val += 1j*fsum(0.5*(1+mu*x)*sin(a*(x-mu)) for x in (-1,1))
                    for w,u in zip(other,means):
                        val *= cexp(1j*pi*h*w*(1+u))*sinc(c*(a+pi*h*w))
                    return val
                direct += shifted*max(0,1-abs(k)/5)*term(k+ins)
                folded += (shifted*max(0,1-abs(k-ins)/5)*full_phase*centered
                           * math.prod(sinc(c*(t0+pi*(j+k*w))) for w in other))
            assert abs(direct-folded) < 2e-13
    for order in (2, 7, 13):
        for x in (0, 0.125, 0.315, 2/3):
            kernel = abs(sum(cexp(2j*pi*j*x) for j in range(order)))**2/order
            poly = sum((1-abs(j)/order)*cexp(2j*pi*j*x)
                       for j in range(1-order, order))
            assert abs(kernel-poly) < 2e-12 and kernel >= 0

    # Compare midpoint quadrature to the Gaussian integral in dimension two.
    # The derivative with a centered linear insertion cancels by symmetry.
    a, b, e = 1.7, 0.85, 0.32
    h = 0.1
    vals = []
    deriv = []
    for i, j in product(range(-110, 111), repeat=2):
        u, v = i*h, j*h
        wt = h*h*exp(-(a*u*u+2*e*u*v+b*v*v)/2)
        vals.append(wt)
        deriv.append(wt*(0.8*u-0.45*v))
    assert abs(fsum(vals)-2*pi/sqrt(a*b-e*e)) < 1e-10
    assert abs(fsum(deriv)) < 1e-12


def conditional_scales():
    # A finite Markov chain of parity layers, each normalized separately.
    # This bounds atoms of the separated scores in this chain. It is not
    # the full tilted extension law in the proof.
    patterns = [z for z in product((-1, 1), repeat=4) if z[0]*z[1]*z[2]*z[3] == 1]
    def layer(prefix):
        ans = []
        for u in patterns:
            t = u if not prefix else (prefix[-1]*u[0], *u[1:])
            w = 1
            for x, a in zip(t, (1, -2, 3, 1)):
                w *= 40+a*x
            ans.append((tuple(t), w))
        z = sum(w for _, w in ans)
        return [(t, Q(w, z)) for t, w in ans]
    rho = Q(0)
    assert layer((-1,)) != layer((1,))
    for p in [(), (-1,), (1,)]:
        probs = {}
        for t, w in layer(p):
            a = t[0]+2*t[1]+t[3]
            probs[a] = probs.get(a, Q(0))+w
        rho = max(rho, *probs.values())
    assert 0 < rho < Q(1, 2)
    branches = [((), Q(1), 0)]
    for j in range(4):
        new = []
        for p, m, score in branches:
            for t, w in layer(p):
                a = t[0]+2*t[1]+t[3]
                new.append((t, m*w, 100*score+a))
        branches = new
        scores = {}
        for _, m, a in branches:
            scores[a] = scores.get(a, Q(0))+m
        assert sum(scores.values()) == 1
        assert max(scores.values()) <= rho**(j+1)


def order_count():
    # Enumerate monotone first-exclusion sequences with plateaus.
    for times in combinations_with_replacement(range(13), 5):
        steps = [b-a for a, b in zip(times, times[1:])]
        assert sum(steps) == times[-1]-times[0]
        if min(steps) >= 2:
            assert times[-1]-times[0] >= 8
        else:
            i = steps.index(min(steps))
            assert len(range(times[i], times[i+1]+1)) <= 2
    for x in (Q(i, 7) for i in range(-21, 22)):
        for j in range(-3, 4):
            for rem in range(7):
                b = j+Q(rem, 7)
                if x <= b and x > j:
                    assert x.denominator != 1


def boolean_semantics():
    # A Boolean consequence can fail at an integral score of a fractional point.
    for x, y in product((0, 1), repeat=2):
        if 2*x + y <= 1:
            assert 2*x - y <= 0
    x, y = Q(1, 2), Q(0)
    assert 2*x + y == 1 and 2*x - y == 1


def LPS_generators():
    # Compute the projective Cayley generators for p=13. For one prime
    # of each type, enumerate their subgroup, without spectral numerics.
    quaternions = [(a, b, c, d) for a in (1, 3)
                   for b, c, d in product((-2, 0, 2), repeat=3)
                   if a*a + b*b + c*c + d*d == 13]
    assert len(quaternions) == 14
    for q in (17, 37):
        squares = {j*j % q for j in range(q)}
        root = next(j for j in range(q) if j*j % q == q-1)
        inverses = [0] + [pow(j, -1, q) for j in range(1, q)]

        def normalize(a, b, c, d):
            mult = inverses[a % q or b % q or c % q or d % q]
            assert mult
            return a*mult % q, b*mult % q, c*mult % q, d*mult % q

        def multiply(u, v):
            a, b, c, d = u
            e, f, g, h = v
            return normalize(a*e+b*g, a*f+b*h, c*e+d*g, c*f+d*h)

        identity = (1, 0, 0, 1)
        generators = set()
        for a, b, c, d in quaternions:
            m = a+root*b, c+root*d, -c+root*d, a-root*b
            assert (m[0]*m[3] - m[1]*m[2]) % q == 13
            generators.add(normalize(*m))
        assert len(generators) == 14 and identity not in generators
        assert all(normalize(d, -b, -c, a) in generators
                   for a, b, c, d in generators)
        seen, queue = {identity}, [identity]
        for u in queue:
            for v in generators:
                w = multiply(u, v)
                if w not in seen:
                    seen.add(w)
                    queue.append(w)
        index = 2 if 13 in squares else 1
        assert index == (2 if q == 17 else 1)
        assert len(seen) == q*(q*q-1)//index
        # At s/v=1/28 the internal-edge estimate is strictly below four.
        assert 13*27**2 < (4*28-7)**2
        assert 7*len(seen) == 14*len(seen)//2



def comparison_budgets():
    # Test (A,T,q,B) and the spare margin used for sparse compensation.
    for c in (Q(1, 101), Q(1, 256)):
        for d in (3, 4, 14):
            d0 = 1+16*d
            base = 512*d0
            assert Q(3*d0, base) < Q(1, 32)
            assert Q(4, base) < Q(1, 16) and Q(3, base) < Q(1, 32)
            for L in (2, 17, 128):
                C1, C2 = 4, 9
                C3sq = max(64*d0, 1024*C1)
                A2, T = C3sq*L, (C2+2)*L
                q = ceil(100*A2/c**2)
                B = 100*(q+A2+T)
                assert c*c*q <= Q(B, 2) and T+Q(A2, 2) <= Q(B, 8)
                assert min(Q(B, 8), q*c/2) > 4*A2/c
                assert 16*d0*L <= Q(A2, 4)
                assert Q(A2, 64*C1) >= 16*L
                assert 24+24+2 < 64 and 12+24*Q(1, 4) < 24
                assert c+c/4+c/2 == 7*c/4 < 2*c
                assert 5*c <= 10*c < 12*c
            # Strict exterior expansion gives the boundary also at equality.
            h = max(Q(2), Q(d+1, 2))
            for size in range(1, 25):
                neighbors = floor(h*size)+1
                assert (neighbors if size == 1 else 2*neighbors-d*size) >= max(3, size)
        for L in (1024, 4096):
            assert L**2 > 8/c**2 and L**6 > 32/c
            A, T, q, B = L**7, L**8, L**16, L**20
            assert c*c*q <= B//2 and T+A*A//2 <= B//8
            assert min(B//8, q*c/2) > 4*A*A/c
            assert 2*L**2+L**6 < A and L**3+1 < T
            assert 2**2 * 29 * L**9 < (L**6-4-L**5)**2


def long_intervals():
    # Exponents are affine on each side of the breakpoint. Check the
    # endpoints and a strict interior point of each piece separately.
    one, third, half = Q(1), Q(1, 3), Q(1, 2)
    for left, right in ((Q(0), third), (third, half)):
        for beta in (left, (left+right)/2, right):
            root, batch = (1+beta)/2, 2*beta
            cost = max(root, batch)
            expected = (1-beta)/2 if beta <= third else 1-2*beta
            assert 1-cost == expected
            assert (cost < 1) == (beta < half)
            assert (batch == root) == (beta == third)
            assert 1-2*cost <= -beta and cost >= 2*beta
    for beta in (Q(0), half, Q(99, 100), one):
        assert (1-beta > 0) == (beta < 1)
        # u ranges from log(2n) to n^beta, with the same k_* throughout.
        for exponent in (0, beta/2, beta):
            assert (1-exponent)+exponent == 1
            assert 1-exponent >= 1-beta and exponent/2 <= beta/2
    assert 1024//64 > max(2+3, 5+3)
    assert Q(7, 4) + Q(4, 64) < 2 and Q(1, 4096) < half


def local_moment_budget():
    d = 3
    for occurrence in (1, 2, 17):
        D1, D2 = (4*occurrence+4)**12, (4*occurrence+4)**8
        colors = (32*D2)**3
        for j in range(3, 15):
            assert j*(16*D2)**j <= colors**(j-2)
            assert occurrence*sum((d*occurrence)**(2*s-2)
                                  for s in range(1, 2*j)) <= D2**j
        assert Q(1, 4**3)/(1-Q(1, 4)) <= Q(1, 3)
        assert D1 >= (4*occurrence+4)**6 and 3**2 < 4**3
    C5, D4, D3 = 1, 12, 24
    assert D4 > C5+10 and D3 > 2*C5+20
    assert Q(C5, 2)-Q(D3, 4) < 0 and Q(C5, 2)-D4 < 0
    assert 20**2//8 == 50 and Q(20, 200) < Q(1, 2)
    for ell in (1, 2, 3, 5, 32, 1001):
        M = 48*ell
        R = 512*(1+16*d)*M
        w0 = M//4
        assert 12*ell <= w0
        assert 2*(3*M+1)+2*w0+1+12*ell <= R//16
        r = 1 << (ell-1).bit_length()
        assert ell <= r < 2*ell
        assert max(4*ell, 2*ell+1, 2*r) <= 8*ell
        assert 3*(4*ell) <= w0
        j = 1
        while j < r:
            assert ell+j <= 2*ell and 2*ell+2*j <= 4*ell
            j *= 2
        assert j == r
    # A favorable first answer has conditional gain >= 1/sqrt(n).
    for b in ((3, -4, 0), (1, -1, 1, 1), (0, -11, 2, -2)):
        n = len(b)
        i = max(range(n), key=lambda j: abs(b[j]))
        favorable = [dot(x, b) for x in product((-1, 1), repeat=n) if b[i]*x[i] > 0]
        assert Q(sum(favorable), len(favorable)) == abs(b[i])
        assert n*b[i]**2 >= sq(b) and max(favorable)**2 <= n*sq(b)
        assert sum(y > 0 for y in favorable)*n >= len(favorable)


def truncated_product():
    # Equal-magnitude tails of length ell make sqrt(ell)*tau rational.
    # Independent signs give an exhaustive check of all moments used here.
    count = 0
    for ell, head, tail, colors in product(range(1, 5), (0, 1, 3),
                                           (0, 1, 2), (1, 2, 3)):
        b = tuple((-1)**i*(head+tail if i < ell else tail)
                  for i in range(2*ell))
        M = sum(map(abs, b[:ell]))
        T = ell*tail
        assert T*T == ell*sq(b[ell:])
        R = M+T
        # K-functional comparison for all coordinate splits b = x + y.
        for group in subsets(range(len(b))):
            norm1 = sum(abs(b[j]) for j in group)
            norm2_sq = sum(x*x for j, x in enumerate(b) if j not in group)
            assert max(0, R-2*norm1)**2 <= 4*ell*norm2_sq
        if R:
            a = tuple(Q((x > 0)-(x < 0), 4) if i < ell else Q(ell*x, 4*R)
                      for i, x in enumerate(b))
            assert dot(a, b) == (M+Q(T*T, R))/4 >= Q(3*R, 16)
        else:
            a = (Q(0),)*len(b)
        assert max(map(abs, a)) <= Q(1, 4) and sq(a) <= Q(ell, 8)
        parts = [tuple(range(j, len(b), colors)) for j in range(colors)]
        I = max(parts, key=lambda group: sum(a[i]*b[i] for i in group))
        terms = [(S, math.prod(a[i] for i in S)) for S in subsets(I, ell)]
        D = sum(x*x for _, x in terms)
        # Clear all denominators before enumerating sign patterns.
        den = math.prod(x.denominator for x in a)
        integer_terms = [(S, int(x*den)) for S, x in terms]
        rows = []
        for signs in product((-1, 1), repeat=len(b)):
            val = sum(x*math.prod(signs[i] for i in S) for S, x in integer_terms)
            rows.append((signs, val**2))
        assert Q(sum(v for _, v in rows), len(rows)*den**2) == D >= 1
        fourth = Q(sum(v*v for _, v in rows), len(rows)*den**4)/D**2
        assert fourth <= math.prod(1+6*a[i]**2+a[i]**4 for i in I)
        assert sum(6*a[i]**2+a[i]**4 for i in I) <= Q(7*ell, 8)
        gain = 0
        for i in range(len(b)):
            h = Q(sum(x[i]*v for x, v in rows), len(rows)*den**2)
            if i not in I:
                assert h == 0
                continue
            partial = sum(x*x for S, x in terms if i not in S and len(S) < ell)
            assert h == 2*a[i]*partial
            assert 8*partial >= 7*math.prod(1+a[j]**2 for j in I if j != i)
            assert h*b[i]/D >= a[i]*b[i]
            gain += h*b[i]/D
        assert gain >= Q(3, 16*colors)*R
        count += 1
    assert count == 108


def main():
    groups = (
        ("Common arguments",
         (manuscript_parameters, boolean_semantics, DAG_example, order_count, check_bases,
          basis_fourier_bounds, input_parameters, density_endpoints,
          weighted_residuals, comparison_budgets, long_intervals)),
        ("Random clauses of width at least four",
         (clause_parameters, closure_checks, triple_law, pair_law,
          conditional_covariance, lattice_volume, old_periods,
          affine_gaussian, residuals, frequency_packing,
          separation_residual, ordered_lists)),
        ("Parity constraints and Tseitin formulas",
         (parity_closures, partition_functions, score_window,
          prefix_multipliers, graph_parameters, graph_closures,
          graph_lattices, moving_prefixes, folded_integrals,
          conditional_scales, check_common_space, LPS_generators)),
        ("Random clauses of width three",
         (adaptive_queries_and_moments, inconsistent_local_queries,
          local_moment_budget, truncated_product)),
    )
    count = 0
    for name, checks in groups:
        print(name)
        for test in checks:
            test()
            count += 1
            print("  PASS", test.__name__.replace("check_", "").replace("_", " "))
    print("All {} finite checks passed. The asymptotic bounds are analytic.".format(count))


if __name__ == "__main__":
    main()
