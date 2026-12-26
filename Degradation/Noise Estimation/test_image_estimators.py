"""Tests of noise_core on synthetic data with known answers; no data needed.

Covers
    Section 9a   image estimators CR, MR, HYNPE, MS21   (image notebook Cells 5i, 5ii)   tests 1–7
    Section 1b   line tone                              (Calibration Frames, Cell 3b)    tests 8–10
    Section 10   stripes                                (image notebook Cell 5iii)       tests 11–16
    Not tested: 9b only averages Section 8's prediction; 9c only formats output.

Inputs
    Tests 1–7    seed 0; smooth spectra mixed at random (DN), plus noise of known size.
    Tests 8–10   seed 1; noisy dark-frame series with a set tone.
    Tests 11–16  seed 2; smooth spectra mixed at random (R), noise level varying between bands.

Tests (limits in TOL; a failure stops the run with the test's number)
    #   Checks that                                          Pass if
    1   CR's regression = brute-force least squares          rtol 1e-6
    2   CR = pysptools' est_noise (a HySime port)            ≤ 1e-8
    3   MR recovers each band's variance, ρ = 0 and 0.3      MR, ρ₁ within 0.01
    4   MR unchanged with 2, 5 and 8 diagonals               within 0.01
    5   HYNPE's ML step recovers a (true signal given)       within 0.1; converged
    6   MR and MS21 totals, from the image                   within 0.02
    7   5000 readings of one band masked out                 CR within 0.01
    8   alias of 33.56 Hz at the four frame rates            within 1e-4
    9   best_f0 finds a set tone                             Δf₀ ≤ 0.05 Hz; ΔA ≤ 5 %
    10  coherence: one shared tone vs a phase per pixel      κ ≥ 0.9; ≤ 0.1
    11  whitened HySime finds the true number of spectra     exact
    12  projection keeps the signal; twice = once            ≤ 0.1 σ; ≤ 1e-10
    13  clean replaces impulses, not Gaussian noise          all within 5 σ; ≤ 1e-4
    14  pattern recovers a stripe                            corr ≥ 0.99
    15  half_corr: stripe vs content changing along track    ≥ 0.95; ≤ 0.2
    16  halves_slope reads the stripe form                   |β| ≤ 0.1 if additive; rising
    Tests 8–10 and 11–15 moved from test_synth_core.py with their functions.

Meaning for the notebooks
    1–2    The fast regression is exact, so every estimator built on it starts right.
    3–4    MR is unbiased on noise alone, so its excess on the scene comes from the scene (Cell 5ii); CR reads high
           (1.07×), as Cell 5i notes. More diagonals change nothing on noise, so the scene's ρ₁ is an upper bound.
    5–6    MR's total holds when noise grows with signal. MS21 reads b low (0.92×), HYNPE high (1.15×); these biases
           do not carry over to the scene, so Cell 5ii reads both parts against 1.
    7      Leaving filled, saturated and invalid readings out does not bias a band's variance.
    8–10   Cell 3b finds f₀ and A from 50 dark frames, and κ tells a shared tone from a local one.
    11–16  Cell 5iii keeps the scene, removes impulses only, and measures C and β. Noise lowers β, so the Synthetic
           Noise notebook calibrates it into w.

References
    Bioucas-Dias & Nascimento 2008 (tests 2, 11); Mahmood et al. 2017 (3, 4); Acito et al. 2011 (5); Mahmood &
    Sears 2021 (6).

Run
    On GitHub (Actions, .github/workflows/estimator-tests.yml) when noise_core.py or this file changes; by hand from
    the repository root: python "Degradation/Noise Estimation/test_image_estimators.py". Not in the notebook kernel:
    it replaces fenix_core with a stub.
"""
import sys
import time
import types
import warnings
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# Setup: fenix_core stub (noise_core reads fx.CEIL at import, Section 7), noise_core from this folder, seed, limits.
fx = types.ModuleType("fenix_core")
fx.CEIL = {"VNIR": 4095, "SWIR": 65535}
sys.modules["fenix_core"] = fx
sys.path.insert(0, str(Path(__file__).resolve().parent))
import noise_core as nc                                                              # noqa: E402

warnings.simplefilter("error", RuntimeWarning)                                       # any numerical warning fails
rng = np.random.default_rng(0)
TOL = {1: 1e-6, 2: 1e-8, 3: 0.01, 4: 0.01, 5: 0.1, 6: 0.02, 7: 0.01,                 # pass limits (docstring, Tests)
       8: 1e-4, 9: (0.05, 0.05), 10: (0.9, 0.1), 12: (0.10, 1e-10), 13: (1e-4, 5.0), 14: 0.99, 15: (0.95, 0.2),
       16: (0.1, 0.5)}


def scene(N=60000, p=120, K=8):
    """Low-rank synthetic scene (DN): K smooth positive spectra mixed with Dirichlet abundances."""
    E = np.array([np.convolve(rng.normal(size=p + 20).cumsum(), np.ones(9) / 9, "valid")[:p] for _ in range(K)])
    E = 2000 + 400 * (E - E.min(1, keepdims=True))
    return rng.dirichlet(np.ones(K) * 0.7, N) @ E                                    # (N, p)


def est_additive_noise(r):
    """pysptools' est_noise (HySime port), additive branch; np.float → float. r: bands × pixels."""
    small = 1e-6; L, N_ = r.shape; w = np.zeros((L, N_))
    RR = r @ r.T; RRi = np.linalg.pinv(RR + small * np.eye(L))
    for i in range(L):
        XX = RRi - np.outer(RRi[:, i], RRi[i, :]) / RRi[i, i]
        RRa = RR[:, i].copy(); RRa[i] = 0
        beta = XX @ RRa; beta[i] = 0
        w[i] = r[i] - beta @ r
    return w


S = scene(); N, p = S.shape
M = np.ones((N, p), bool)

# ----------------------------------------------------------------------------------------------------------------------
# 1. CR's regression vs brute-force least squares, uncentred and centred: residuals and coefficients, 3 bands.
X = S + rng.normal(size=S.shape) * 5
for centre in (False, True):
    E, G, mu = nc._regress(X, centre)
    for i in (0, 57, p - 1):
        Z = X - (X.mean(0) if centre else 0)
        Zi = np.delete(Z, i, 1)
        b, *_ = np.linalg.lstsq(Zi, Z[:, i], rcond=None)
        e = Z[:, i] - Zi @ b
        assert np.allclose(e, E[:, i], rtol=TOL[1], atol=TOL[1] * np.abs(e).max()), (1, centre, i)
        assert np.allclose(np.delete(G[i], i), b, rtol=10 * TOL[1], atol=1e-8), (1, centre, i)
print("1. CR's regression = brute-force least squares (uncentred, centred): identical")

# ----------------------------------------------------------------------------------------------------------------------
# 2. CR vs pysptools' est_noise, uncentred: band variances.
w = est_additive_noise(X.T)
E0, _, _ = nc._regress(X, False)
d = np.abs((w ** 2).mean(1) - (E0 ** 2).mean(0)) / (E0 ** 2).mean(0)
assert d.max() < TOL[2], 2
print(f"2. CR = HySime port (pysptools est_noise): largest relative difference {d.max():.1e}")

# ----------------------------------------------------------------------------------------------------------------------
# 3. MR on band-varying noise, neighbouring bands uncorrelated (ρ = 0) and correlated (ρ = 0.3).
sig2 = 25 * (1 + 0.8 * np.sin(np.linspace(0, 3, p)))
lag1 = np.abs(np.subtract.outer(np.arange(p), np.arange(p))) == 1
for rho in (0.0, 0.3):
    C = np.diag(sig2) + rho * np.sqrt(np.outer(sig2, sig2)) * lag1
    Xr = S + rng.normal(size=S.shape) @ np.linalg.cholesky(C).T
    o = nc.estimate(Xr, M)
    r1 = np.median(o["mr_cov"][1] / np.sqrt(o["mr"][:-1] * o["mr"][1:]))
    assert abs(np.median(o["mr"] / sig2) - 1) < TOL[3] and abs(r1 - rho) < TOL[3], 3
    print(f"3. ρ = {rho}: MR {np.median(o['mr'] / sig2):.3f} of the truth (worst band off by "
          f"{np.max(np.abs(o['mr'] / sig2 - 1)):.3f}), ρ₁ {r1:+.3f} | CR {np.median(o['cr'] / sig2):.3f}")
    X = Xr if rho == 0.0 else X                                                      # test 4 uses the ρ = 0 cube

# ----------------------------------------------------------------------------------------------------------------------
# 4. MR with 2, 5 and 8 diagonals on the uncorrelated cube: should not change.
E1, G1, _ = nc._regress(X, True)
out = []
for nd in (2, 5, 8):
    m = nc._mr(E1, G1, M, nd)
    assert abs(np.median(m["var"] / sig2) - 1) < TOL[4], 4
    out.append(f"{nd}: MR {np.median(m['var'] / sig2):.3f}, "
               f"ρ₁ {np.median(m['cov'][1] / np.sqrt(m['var'][:-1] * m['var'][1:])):+.3f}")
print("4. Diagonals, true ρ = 0 → " + " | ".join(out))

# ----------------------------------------------------------------------------------------------------------------------
# 5. Signal-dependent noise σ² = a·s + b: HYNPE's ML step given the true signal and noise (every 10th band).
a, b = 0.006, 4.0
X = S + rng.normal(size=S.shape) * np.sqrt(a * S + b)
g = [nc._hynpe_band(X[:, i] - S[:, i], S[:, i]) for i in range(0, p, 10)]
assert all(v[2] for v in g) and abs(np.median([v[0] for v in g]) / a - 1) < TOL[5], 5
print(f"5. HYNPE, true signal and noise given: a {np.median([v[0] for v in g]) / a:.3f}, "
      f"b {np.median([v[1] for v in g]) / b:.3f} of the truth; all bands converged: {all(v[2] for v in g)}")

# ----------------------------------------------------------------------------------------------------------------------
# 6. Everything from the image: total (MR, MS21, HYNPE, CR) and split (MS21, HYNPE).
t0 = time.time(); o = nc.estimate(X, M, sd=True); dt = time.time() - t0
true_mean = a * S.mean(0) + b
assert abs(np.median(o["mr"] / true_mean) - 1) < TOL[6] and abs(np.median(o["ms_mean"] / true_mean) - 1) < TOL[6], 6
print(f"6. From the image ({dt:.1f} s), total ÷ truth: MR {np.median(o['mr'] / true_mean):.3f}, "
      f"MS21 {np.median(o['ms_mean'] / true_mean):.3f}, HYNPE {np.median(o['hy_mean'] / true_mean):.3f}, "
      f"CR {np.median(o['cr'] / true_mean):.3f}")
print(f"   Split ÷ truth: MS21 a {np.median(o['ms_t']) / a:.3f}, b {np.median(o['ms_n']) / b:.3f} "
      f"({o['ms_neg']} negatives) | HYNPE a {np.median(o['hy_sd']) / a:.3f}, b {np.median(o['hy_si']) / b:.3f} "
      f"(converged {o['hy_ok'].mean():.2f})")

# ----------------------------------------------------------------------------------------------------------------------
# 7. Statistic mask: band 3 loses 5000 of its readings; its variance should not move.
M2 = M.copy(); M2[:5000, 3] = False
o2 = nc.estimate(X, M2)
assert abs(o2["cr"][3] / o["cr"][3] - 1) < TOL[7], 7
print(f"7. Mask: band 3 with 5000 readings left out, CR {o2['cr'][3] / o['cr'][3]:.3f} of the full band")

# ----------------------------------------------------------------------------------------------------------------------
# 8–10. Section 1b, line tone (the fit used by the Calibration Frames notebook, Cell 3b). Own seed.
rng_t = np.random.default_rng(1)
FPS8 = {"Core 30": 26.46, "Core 40": 35.21, "Core 50": 43.86, "Core 60": 52.63}
a8 = {n: float(nc.alias(33.56, f)) for n, f in FPS8.items()}
assert max(abs(a8[n] - v) for n, v in zip(FPS8, (0.2683, 0.0469, 0.2348, 0.3623))) <= TOL[8], (8, a8)
print("8. alias: " + ", ".join(f"{n} {v:.4f}" for n, v in a8.items()) + " cycles/line")

A_GRID, F0_GRID = np.arange(0.005, 0.5, 0.0005), np.arange(0.5, 150.0, 0.01)
fps9 = {n: FPS8[n] for n in ("Core 40", "Core 50", "Core 60")}
ser = {n: 5.5 * np.sin(2 * np.pi * float(nc.alias(33.56, f)) * np.arange(50) + rng_t.uniform(0, 2 * np.pi))
          + rng_t.normal(size=50) for n, f in fps9.items()}
fits = nc.best_f0({n: nc.r2_curve(v, A_GRID) for n, v in ser.items()}, fps9, A_GRID, F0_GRID)
A9 = np.mean([nc.sine_fit(v, float(nc.alias(fits[0][0], fps9[n])))[1] for n, v in ser.items()])
assert abs(fits[0][0] - 33.56) <= TOL[9][0] and abs(A9 / 5.5 - 1) <= TOL[9][1], (9, fits, A9)
print(f"9. best_f0: {fits[0][0]:.2f} Hz (true 33.56; sum of R² {fits[0][1]:.2f}, next {fits[1][0]:.2f} Hz at "
      f"{fits[1][1]:.2f}); amplitude {A9:.2f} DN (true 5.5)")

t10, a10 = np.arange(50), 0.2348
cube10 = lambda ph: 5.5 * np.sin(2 * np.pi * a10 * t10[None, :, None] + ph) + rng_t.normal(size=(60, 50, 40))
shared = cube10(rng_t.uniform(0, 2 * np.pi, 1))
local = cube10(rng_t.uniform(0, 2 * np.pi, (60, 1, 40)))
k10 = [nc.coherence(c - c.mean(1, keepdims=True), np.ones((60, 40), bool), a10)["kappa"] for c in (shared, local)]
assert k10[0] >= TOL[10][0] and k10[1] <= TOL[10][1], (10, k10)
print(f"10. coherence: κ {k10[0]:.3f} for a shared tone, {k10[1]:.3f} for one with its own phase per pixel")


# ----------------------------------------------------------------------------------------------------------------------
# 11–16. Section 10, stripes (image notebook Cell 5iii). Own seed and cube (R), so tests 1–10 are unchanged.
rng_s = np.random.default_rng(2)
X_, T_, L_, K_ = 60, 80, 60, 8
E_ = np.array([np.convolve(rng_s.normal(size=L_ + 20).cumsum(), np.ones(9) / 9, "valid")[:L_] for _ in range(K_)])
E_ = 0.2 + 0.05 * (E_ - E_.min(1, keepdims=True))
S_ = rng_s.dirichlet(np.ones(K_) * 0.7, (X_, T_)) @ E_                              # (x, line, band), R
sig_ = 0.002 + 0.018 * np.exp(-0.5 * ((np.arange(L_) - 45) / 8) ** 2)              # noise σ per band
Y_ = S_ + rng_s.normal(size=S_.shape) * sig_

B_, k_ = nc.basis(Y_.reshape(-1, L_))
assert k_ == K_, (11, k_)
print(f"11. whitened HySime: k = {k_} (true {K_})")

err = np.sqrt(((nc.project(S_, B_) - S_) ** 2).mean((0, 1)))
P1 = nc.project(Y_, B_)
assert (err / sig_).max() <= TOL[12][0] and np.abs(nc.project(P1, B_) - P1).max() <= TOL[12][1], 12
print(f"12. projection: signal error ≤ {(err / sig_).max():.4f} of the noise σ; projecting twice = once")

q_ = rng_s.normal(size=L_)                                      # a spectral direction outside the patterns (whitened)
q_ -= B_[0] @ (B_[0].T @ q_)
var_ = np.broadcast_to(sig_ ** 2, Y_.shape)
_, f0 = nc.clean(Y_, var_)
hit = rng_s.random(Y_.shape) < 1e-3
Yi = Y_ + hit * 20 * sig_ * rng_s.choice([-1, 1], Y_.shape)
Yc, _ = nc.clean(Yi, var_)
z13 = (np.abs(Yc - Y_) / sig_)[hit]                             # replaced value vs impulse-free reading, in σ
assert f0 <= TOL[13][0] and np.abs(Yc - Yi)[hit].min() > 0 and z13.max() <= TOL[13][1], (13, f0, z13.max())
print(f"13. clean: {hit.sum()} impulses all replaced, within {z13.max():.1f} σ of their true value; on noise alone "
      f"{f0:.1e} of readings")

st = rng_s.normal(size=(X_, 1)) * q_[None] * B_[1] * 2          # stripe ≈ 2 σ in each band
st -= st.mean(0)
c14 = np.corrcoef(nc.pattern(Y_ + st[:, None, :], B_).ravel(), st.ravel())[0, 1]
assert c14 >= TOL[14], (14, c14)
print(f"14. pattern: recovered stripe corr {c14:.4f}")

noise = lambda: rng_s.normal(size=S_.shape) * sig_
h = np.zeros_like(S_)                                           # content that differs between the halves
h[:, :T_ // 2], h[:, T_ // 2:] = (rng_s.normal(size=(X_, 1, 1)) * q_ * B_[1] * 2 for _ in range(2))
r_st = nc.half_corr({n: S_ + noise() + st[:, None, :] for n in "ab"}, B_)
r_sc = nc.half_corr({n: S_ + noise() + h for n in "ab"}, B_)
assert r_st[1] / r_st[0] >= TOL[15][0] and r_sc[1] / r_sc[0] <= TOL[15][1], (15, r_st, r_sc)
print(f"15. half_corr cross / same: stripe {r_st[1] / r_st[0]:.3f}, half-varying content {r_sc[1] / r_sc[0]:.3f}")

S16 = S_ * rng_s.uniform(0.4, 1.6, (X_, T_, 1))                 # brightness varies within every column
Rb = S16.mean(1, keepdims=True)


def beta16(w):
    """halves_slope's β for stripes of form w, st·(1 + w·(R / R̄ − 1)), plus noise."""
    Y = S16 + st[:, None, :] * (1 + w * (S16 / Rb - 1)) + noise()
    return nc.halves_slope(Y, nc.project(Y, B_), Y.mean(2), np.ones((X_, L_), bool))[0]


b16 = [beta16(w) for w in (0.0, 0.5, 1.0)]
assert abs(b16[0]) <= TOL[16][0] and b16[2] - b16[0] >= TOL[16][1] and b16[0] < b16[1] < b16[2], (16, b16)
print(f"16. halves_slope: β {b16[0]:+.3f} (additive), {b16[1]:+.3f} (w = 0.5), {b16[2]:+.3f} (∝ R)")