"""Riley et al. (2019, 2020) sample size criteria for a binary-outcome model.
Own implementation; criteria 1, 3 and 4 below are cross-checked with pmsampsize in verify_packages.py.
Criteria: (1) precise overall risk (margin of error <= 0.05),
          (2) mean absolute prediction error MAPE <= 0.05 (van Smeden et al., 2019 formula),
          (3) shrinkage S >= 0.90,
          (4) small optimism in Nagelkerke R2 (<= 0.05).
"""
import numpy as np
from scipy.optimize import brentq


def max_r2cs(phi, n=1):
    # maximum possible Cox-Snell R2 for prevalence phi
    lnl0 = phi * np.log(phi) + (1 - phi) * np.log(1 - phi)
    return 1 - np.exp(2 * lnl0)


def n_crit1_shrinkage(P, r2cs_adj, S=0.90):
    return P / ((S - 1) * np.log(1 - r2cs_adj / S))


def n_crit2_optimism(P, r2cs_adj, phi, S=0.90, delta=0.05):
    mx = max_r2cs(phi)
    Sp = r2cs_adj / (r2cs_adj + delta * mx)
    return P / ((Sp - 1) * np.log(1 - r2cs_adj / Sp))


def n_crit3_intercept(phi, margin=0.05):
    return (1.96 / margin) ** 2 * phi * (1 - phi)


def n_crit4_mape(P, phi, mape=0.05):
    return np.exp((-0.508 + 0.259 * np.log(phi) + 0.504 * np.log(P) - np.log(mape)) / 0.544)


def required(P, phi, r2cs_adj):
    n1 = n_crit1_shrinkage(P, r2cs_adj)
    n2 = n_crit2_optimism(P, r2cs_adj, phi)
    n3 = n_crit3_intercept(phi)
    n4 = n_crit4_mape(P, phi)
    return dict(P=P, shrinkage=n1, optimism=n2, intercept=n3, mape=n4, final=max(n1, n2, n3, n4))


def max_params(N, phi, r2cs_adj):
    f = lambda P: required(P, phi, r2cs_adj)['final'] - N
    return brentq(f, 1, 5000)


if __name__ == '__main__':
    N, events = 569, 212
    phi = events / N
    mx = max_r2cs(phi)
    print('phi', phi, 'max R2cs', mx)
    for frac in (0.15, 0.20, 0.30, 0.50):
        r2 = frac * mx
        print('R2cs_adj = %.0f%% of max = %.3f, Nagelkerke %.3f' % (frac * 100, r2, r2 / mx))
        for P in (10, 30):
            print('   ', {k: round(v, 1) for k, v in required(P, phi, r2).items()})
        print('    max P with N=569:', round(max_params(N, phi, r2), 1))
