"""Chi-square tail probability without scipy: P(chi2_df > x) via the regularized incomplete gamma function."""
import math


def chi2_sf(x, df):
    """P(chi2_df > x) = Q(df/2, x/2), regularized upper incomplete gamma (series / continued fraction)"""
    a, x = df / 2.0, x / 2.0
    if x <= 0:
        return 1.0
    if math.isinf(x):
        return 0.0
    gln = math.lgamma(a)
    if x < a + 1:                                   # series for P, return 1 - P
        ap, s_, d = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            d *= x / ap
            s_ += d
            if abs(d) < abs(s_) * 1e-15:
                break
        return max(0.0, 1.0 - s_ * math.exp(-x + a * math.log(x) - gln))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)   # continued fraction for Q
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h
