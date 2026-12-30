"""Derive exact lifting constants in a cubic number field."""

from fractions import Fraction as F
from functools import cache

from flint import fmpq as Q
from flint import fmpq_poly as P

# If u=A+B in F.7, A^3+B^3=-7/270 and AB=-7/180. Hence
# u^3+7u/60+7/270=0. It has one real root; use exact rational
# polynomial congruences, which are identities at that root.
u = P([0, 1])
law = u**3 + Q(7, 60) * u + Q(7, 270)


def inv(p):
    g, s, _ = p.xgcd(law)
    if g != 1 or p * s % law != 1:
        raise ArithmeticError("non-invertible lifting factor")
    return s


x = u - Q(1, 6)
y = -u / 2 - Q(1, 6)
z = y * y + 3 * (u * u + Q(7, 45)) / 4
g0 = 5 * x * (48 * z - 16 * y + 3) / 32
g1 = -5 * x * (8 * z - y) / 8
g2 = 5 * x * (4 * z + 4 * y - 1) / 16
g3 = -5 * x * y / 8
g4 = 5 * x / 64
r0 = (-g0 + 2 * g1 * g4 * inv(g3)) % law
r1 = (-g2 + g4 + g1 * g4 * inv(g3)) % law
s0 = (g1 - g3 - g3 * r0 * inv(r1)) % law
t0 = r0 - 2 * r1
a, b, g, d, k = [
    p % law for p in [-g4 * inv(g3), g3 * inv(r1), r1 * inv(s0), s0 * inv(t0), inv(t0)]
]


@cache
def weights(length, i):
    # Propagate a single output functional backwards through each lifting step.
    values = {i: P([1])}
    for parity, factor in [(1, a), (0, b), (1, g), (0, d)]:
        out = values.copy()
        for loc, weight in values.items():
            if loc % 2 != parity:
                continue
            for j in (loc - 1, loc + 1):
                u = abs(j) if j < length else 2 * (length - 1) - j
                out[u] = (out.get(u, P([])) - factor * weight) % law
        values = out
    return (
        {loc // 2: x * k % law for loc, x in values.items() if loc % 2 == 0},
        {loc // 2: x * t0 % law for loc, x in values.items() if loc % 2 == 1},
    )


@cache
def adjoint(i):
    state = {i: P([1])}
    result = []
    for n in (512, 256, 128, 64, 32):
        lo, hi = {}, {}
        for j, w in state.items():
            for v, r in zip(weights(n, j), (lo, hi), strict=True):
                for pos, h in v.items():
                    r[pos] = (r.get(pos, P([])) + w * h) % law
        result.append((lo, hi))
        state = lo
    return result


def exact(m, y, x):
    val = P([])
    for n, yweights, xweights in zip(
        (512, 256, 128, 64, 32), adjoint(y), adjoint(x), strict=True
    ):
        for sy, sx in ((1, 0), (0, 1), (1, 1), (0, 0)):
            if not (sy or sx) and n != 32:
                continue
            for j, wy in yweights[sy].items():
                for i, wx in xweights[sx].items():
                    c = m[j + (n // 2) * sy, i + (n // 2) * sx]
                    if c != 0:
                        val += wy * wx * Q(*float(c).as_integer_ratio())
    return val % law


def rational(q):
    return F(int(q.p), int(q.q))


def intervals():
    """Enclose the unique real root, since law' is strictly positive."""
    left, right = Q(-1), Q(0)
    while True:
        mid = (left + right) / 2
        if law(mid) > 0:
            right = mid
        else:
            left = mid
        yield left, right


def enclose(v, bracket):
    if v.degree() > 2:
        raise ValueError("unreduced polynomial")
    x, y = [v[1] * p for p in bracket]
    s, t = [v[2] * p * p for p in bracket]
    return (
        rational(v[0] + min(x, y) + min(s, t)),
        rational(v[0] + max(x, y) + max(s, t)),
    )


def resolve(v):
    """Only rational constants can equal a midpoint in the cubic field."""
    if v.degree() <= 0:
        x = rational(v[0])
        return round(x), x.denominator == 2
    for step, bracket in enumerate(intervals(), start=1):
        lo, hi = enclose(v, bracket)
        if round(lo) == round(hi):
            return round(lo), False
        if step == 512:
            raise ArithmeticError("unresolved half-integer enclosure")
