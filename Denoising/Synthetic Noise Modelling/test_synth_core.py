"""Tests of synth_core on synthetic data with known answers; no data needed.

Covers (synth_core Section, the Synthetic Noise notebook cells that rely on it, tests)
    0–1   random numbers; truth (leftover, smear)          Cells 3, 5, 6    1, 4, 7
    2     base noise model                                 Cell 4           9–11
    3     scene excess                                     Cell 5           12–15
    4     line tone                                        Cell 6           19
    5     generator                                        Cell 6           20–22
    Moved to test_image_estimators.py with their functions: 2, 3, 5, 6, 8 (noise_core Section 10) and 16–18 (Section
    1b). Not tested: base_variance, as_scene and read_noise need the data; Cells 4 and 6 check them on the real cubes.

Inputs
    Tests 1–7    seed 0; smooth spectra mixed at random (R), noise level varying between bands.
    Tests 9–22   seed 1, their own inputs; tests 20–21 draw their noise with seed 7.

Tests (limits in TOL; a failure stops the run with the test's number)
    #   Checks that                                                     Pass if
    1   draw_rng: the same draw repeats; another draw or detector is    equal; |corr| ≤ 0.01
        uncorrelated
    4   exact leftover = Monte Carlo (line offset, 3 dead columns)      within 0.01
    7   smear: equal lengths change nothing, two re-smears equal one,   ≤ 1e-10; within 0.02
        white-noise power changes by smear_gain
    9   group_factor puts each group's ratio on its bands               exact
    10  fit_xcorr recovers a and φ from exact correlations              ≤ 1e-4; ≤ 1e-3
    11  ar1, pix_field: unit variance, correlations as set              within 0.01; 0.003
    12  base_noise: every term in its place and size                    within 0.02; exact
    13  excess_stats recovers a known excess and its correlations       e within 0.015; ρ within 0.03
    14  excess_field: unit variance, lag-1 correlations as set          within 0.01; 0.005
    15  e_level: linear between the tercile medians, flat outside       exact
    19  tone_line: variance A²/2                                        within 0.01
    20  synth_noise: E and the tone leave the base noise unchanged; a   exact
        draw is remade exactly
    21  synth_noise: E of variance e·V_w; the tone the same in every    within 0.02; 1e-4 DN; 0.01
        pixel and band
    22  stripe_form: along-track mean C for any w; w = 0 gives C        to float32

Meaning for the notebook
    1        The cores of a draw share their noise; different draws are independent.
    4, 7     The noise T_40 keeps is computed exactly, even with dead elements; each clean cube gets exactly its own
             smear.
    9–11     Cell 4's band groups and correlation fit are exact, and its pixel noise has the measured correlations.
    12–15    Every base-noise term enters where and as large as the model says; Cell 5 measures the excess without
             bias.
    19–22    Cell 6's tone, E and stripes enter with the sizes the model sets; every draw is remade from its number.

References
    Inamdar et al. 2020 (test 7: motion blur as a box); Sandve et al. 2013 (test 1: record random seeds).

Run
    On GitHub (Actions, .github/workflows/synth-tests.yml) when synth_core.py, noise_core.py or this file changes; by
    hand from the repository root: python "Degradation/Synthetic Noise/test_synth_core.py". noise_core is loaded from
    Degradation/Noise Estimation, with a fenix_core stub.
"""
import sys
import types
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
fx = types.ModuleType("fenix_core")                               # stub: noise_core reads fx.CEIL at import
fx.CEIL = {"VNIR": 4095, "SWIR": 65535}
sys.modules["fenix_core"] = fx
sys.path[:0] = [str(HERE), str(HERE.parent / "Noise Estimation")]
import noise_core as nc  # noqa: E402
import synth_core as sc  # noqa: E402

warnings.simplefilter("error", RuntimeWarning)  # any numerical warning fails the run
rng = np.random.default_rng(0)
TOL = {1: 0.01, 4: 0.01, 7: (1e-10, 0.02), 10: (1e-4, 1e-3), 11: (0.01, 0.003), 12: 0.02, 13: (0.015, 0.03),
       14: (0.01, 0.005), 19: 0.01, 21: (0.02, 1e-4, 0.01)}
X_, T_, L_, K_ = 60, 80, 60, 8


def scene():
    """Low-rank synthetic cube (x, line, band) in R: K_ smooth positive spectra, random abundances."""
    E = np.array([np.convolve(rng.normal(size=L_ + 20).cumsum(), np.ones(9) / 9, "valid")[:L_] for _ in range(K_)])
    E = 0.2 + 0.05 * (E - E.min(1, keepdims=True))
    return (rng.dirichlet(np.ones(K_) * 0.7, (X_, T_)) @ E)


S = scene()
sig = 0.002 + 0.018 * np.exp(-0.5 * ((np.arange(L_) - 45) / 8) ** 2)  # noise σ per band
Y = S + rng.normal(size=S.shape) * sig

# ---- Sections 0–1: random numbers and truth (tests 1, 4, 7; 2, 3, 5, 6, 8 moved to test_image_estimators.py) ----

# 1. draw_rng: repeatable within a draw; independent between draws and detectors
a, b = sc.draw_rng("SWIR", 3).standard_normal(10 ** 5), sc.draw_rng("SWIR", 3).standard_normal(10 ** 5)
assert np.array_equal(a, b), 1
for o in (sc.draw_rng("SWIR", 4), sc.draw_rng("VNIR", 3)):
    assert abs(np.corrcoef(a, o.standard_normal(10 ** 5))[0, 1]) <= TOL[1], 1
print("1. draw_rng: reproducible; other draw or detector uncorrelated")

B, _ = nc.basis(Y.reshape(-1, L_))  # the scene's patterns (noise_core Section 10; tested in test_image_estimators.py)

# 4. Exact leftover vs Monte Carlo, for noise with a line offset common to all bands and 3 dead columns
isw = 1 / (1 + 0.3 * rng.random((X_, L_)))
r = 0.5
T4 = 3000  # many lines, so the line offset is well sampled
N = (rng.normal(size=(X_, T4, L_)) * sig + np.sqrt(r) * rng.normal(size=(1, T4, 1)) * isw[:, None, :] * 1e-2)
V = np.broadcast_to(sig ** 2 + r * 1e-4 * isw[:, None, :] ** 2, N.shape)  # each reading's variance
ok = np.ones(N.shape, bool)
ok[:3, :, :] = False  # 3 dead columns: W − D ≈ 0 there, so 1 / (W − D) is huge
isw[:3] = 1e3
N = np.where(ok, N, 0.0)  # dead readings carry no noise
cov = sc.noise_cov(V, ok, r * 1e-4, isw)
lo, mc = sc.leftover(B, cov), (nc.project(N, B) ** 2).mean((0, 1)) / (N ** 2).mean((0, 1))
assert np.abs(lo - mc).max() <= TOL[4], (4, np.abs(lo - mc).max())
print(f"4. leftover: exact {np.median(lo):.3f} vs Monte Carlo {np.median(mc):.3f} (median band); "
      f"largest band difference {np.abs(lo - mc).max():.4f}")

# 7. smear: equal lengths change nothing, two re-smears equal one, white-noise power changes by smear_gain
assert np.abs(sc.smear(Y, 0.6, 0.6) - Y).max() <= TOL[7][0], 7
chain, one = sc.smear(sc.smear(Y, 0.6), 0.9, 0.6), sc.smear(Y, 0.9)
assert np.abs(chain - one).max() <= TOL[7][0], (7, np.abs(chain - one).max())
W = rng.normal(size=(200, 4000, 1))
g = (sc.smear(W, 0.45, 0.599) ** 2).mean() / (W ** 2).mean()
assert abs(g - sc.smear_gain(0.45, 0.599)[0]) <= TOL[7][1], (7, g)
print(f"7. smear: identity and chain exact; white-noise power gain {g:.3f} vs smear_gain "
      f"{sc.smear_gain(0.45, 0.599)[0]:.3f} (Core 30 VNIR, max |H| {sc.smear_gain(0.45, 0.599)[1]:.3f})")

# ---- Section 2: base noise model (tests 9–11) ----

# 9. group_factor: each group's ratio on its bands; groups as noise_core.one_curve (np.array_split)
f9 = sc.group_factor([1.04, 0.99, 1.00], 10)                       # groups of 4, 3, 3 bands
assert np.array_equal(f9, [1.04] * 4 + [0.99] * 3 + [1.00] * 3), (9, f9)
print("9. group_factor: factors on the bands of np.array_split groups")

# 10. fit_xcorr recovers the across-track model from exact correlations at the calibration lags (1–16)
lags = np.array([1, 2, 3, 4, 6, 8, 12, 16])
a10, phi10 = sc.fit_xcorr(lags, 0.026 * 0.74 ** lags)
assert abs(a10 - 0.026) <= TOL[10][0] and abs(phi10 - 0.74) <= TOL[10][1], (10, a10, phi10)
print(f"10. fit_xcorr: a = {a10:.4f} (true 0.026), φ = {phi10:.3f} (true 0.74)")

# 11. ar1 and pix_field: unit variance, correlations as set (large fields, so sampling error ≈ 0.0006)
rng1 = np.random.default_rng(1)
corr = lambda u, v: float((u * v).mean() / np.sqrt((u ** 2).mean() * (v ** 2).mean()))
x11 = sc.ar1(rng1.standard_normal((1000, 1000)), 0.5, 0)               # AR(1) along axis 0
F = sc.pix_field(rng1, (400, 400, 20), xc=(0.026, 0.74), rho_t=-0.0135)
dev = {"AR(1) variance": abs(x11.var() - 1), "field variance": abs(F.var() - 1)}
err = {"AR(1) lag 1": corr(x11[:-1], x11[1:]) - 0.5, "between lines": corr(F[:, :-1], F[:, 1:]) + 0.0135,
       **{f"across, lag {k}": corr(F[:-k], F[k:]) - 0.026 * 0.74 ** k for k in (1, 2, 4, 8)}}
assert max(dev.values()) <= TOL[11][0] and max(map(abs, err.values())) <= TOL[11][1], (11, dev, err)
print(f"11. ar1, pix_field: variance within {max(dev.values()):.4f} of 1; correlations within "
      f"{max(map(abs, err.values())):.4f} of the set values")

# ---- Section 3: scene excess (tests 12–15) ----

# 12. base_noise: every term in its place and size
X12, T12, L12 = 50, 400, 6
isw12 = 1 / (1 + rng1.random((X12, L12)))
one = np.ones((X12, T12, L12), np.float32)
terms = dict(pix=2e-6 * one, shot=1e-6 * one, dD=3e-7 * one, dW=2e-7 * one)
val = np.ones((X12, T12, L12), bool)
N12 = sc.base_noise(rng1, terms, val, isw12, r=0.4, rl=0.2)
want = (3.5e-6 + (0.4 + 0.2) * isw12[:, None, :] ** 2).mean()
assert abs(N12.var() / want - 1) <= TOL[12], (12, N12.var() / want)
zero = {k: 0 * one for k in terms}
Nr = sc.base_noise(rng1, zero, val, isw12, r=0.4, rl=0.0) / isw12[:, None, :]       # line offset alone, in DN
Nd = sc.base_noise(rng1, dict(zero, dD=terms["dD"]), val, isw12, r=0.0, rl=0.0)    # dark-reference error alone
val[0, 0, 0] = False
assert np.allclose(Nr, Nr[:1, :, :1], rtol=1e-5) and np.allclose(Nd, Nd[:, :1], rtol=1e-6), 12
assert sc.base_noise(rng1, terms, val, isw12, 0.4, 0.2)[0, 0, 0] == 0, 12
print(f"12. base_noise: variance {N12.var() / want:.3f} of the sum of the terms; line offset shared, reference errors "
      "fixed, invalid readings 0")

# 13. excess_stats recovers a known excess (0.15; correlations 0.14 across, 0.20 along, 0.23 bands)
X13, T13, L13, K13 = 120, 240, 60, 8
spec = np.array([np.convolve(rng1.normal(size=L13 + 20).cumsum(), np.ones(9) / 9, "valid")[:L13] for _ in range(K13)])
spec = 0.2 + 0.05 * (spec - spec.min(1, keepdims=True))
S13 = rng1.dirichlet(np.ones(K13) * 0.7, (X13, T13)) @ spec
sig13 = 0.002 + 0.004 * np.linspace(0, 1, L13)
B13 = (np.linalg.qr((spec / sig13).T)[0], sig13)                                    # the true patterns, whitened
g13 = sc.excess_field(rng1, S13.shape, 0.14, 0.20, 0.23)
Y13 = S13 + rng1.normal(size=S13.shape) * sig13 + np.sqrt(0.15) * sig13 * g13
st = sc.excess_stats(Y13, rng1.normal(size=S13.shape) * sig13, B13, np.ones(S13.shape, bool))
got13 = {"e": st["e"], "across": st["across"], "along": st["along"], "bands": st["bands"]}
true13 = {"e": 0.15, "across": 0.14, "along": 0.20, "bands": 0.23}
assert abs(got13["e"] - 0.15) <= TOL[13][0] and max(abs(t - 0.15) for t in st["terciles"]) <= 2 * TOL[13][0], (13, st)
assert all(abs(got13[k] - true13[k]) <= TOL[13][1] for k in ("across", "along", "bands")), (13, got13)
print("13. excess_stats: " + ", ".join(f"{k} {got13[k]:.3f} (true {true13[k]})" for k in got13)
      + f"; terciles {', '.join(f'{t:.3f}' for t in st['terciles'])}")

# 14. excess_field: unit variance, lag-1 correlation as set on each axis
G = sc.excess_field(rng1, (200, 200, 40), 0.14, 0.20, 0.23)
lag1 = [corr(G[:-1], G[1:]), corr(G[:, :-1], G[:, 1:]), corr(G[:, :, :-1], G[:, :, 1:])]
assert abs(G.var() - 1) <= TOL[14][0] and max(abs(a - b) for a, b in zip(lag1, (0.14, 0.20, 0.23))) <= TOL[14][1], \
    (14, G.var(), lag1)
print(f"14. excess_field: variance {G.var():.3f}; lag-1 across / along / bands "
      + " / ".join(f"{v:.3f}" for v in lag1) + " (set 0.14 / 0.20 / 0.23)")

# 15. e_level: linear between the tercile medians, flat outside
e15 = sc.e_level(np.array([0.0, 0.1, 0.15, 0.2, 0.5]), [0.1, 0.2, 0.3], [0.05, 0.10, 0.20])
assert np.allclose(e15, [0.05, 0.05, 0.075, 0.10, 0.20]), (15, e15)
print("15. e_level: linear between the tercile medians, flat outside")

# ---- Section 4: line tone (test 19; tests 16–18 moved to test_image_estimators.py) ----

# 19. tone_line: variance A²/2 over many cycles
v19 = sc.tone_line(100_000, 0.2348, 5.5, 0.3).var() / (5.5 ** 2 / 2)
assert abs(v19 - 1) <= TOL[19], (19, v19)
print(f"19. tone_line: variance {v19:.4f} of A²/2")

# ---- Section 5: generator (tests 20–22) ----

# 20. synth_noise: base noise first (E and the tone leave its numbers unchanged); a draw is remade exactly
X20, T20, L20 = 60, 500, 10
isw20 = 1e-3 / (1 + rng1.random((X20, L20)))                       # 1 / (W − D), W − D ≈ 1000–2000 DN
one20 = np.ones((X20, T20, L20), np.float32)
t20 = dict(pix=2e-6 * one20, shot=1e-6 * one20, dD=3e-7 * one20, dW=2e-7 * one20)
val20, lev20 = np.ones((X20, T20, L20), bool), np.full((X20, T20), 0.3)
ex20 = dict(levels=[0.2, 0.3, 0.4], e=[0.2, 0.2, 0.2], across=0.14, along=0.20, bands=0.23)
no_e = dict(ex20, e=[0.0, 0.0, 0.0])
draw20 = lambda ex, A: sc.synth_noise(np.random.default_rng(7), t20, val20, isw20, lev20, 0.4, 0.2, excess=ex,
                                      tone=(0.2348, A))
base20 = draw20(no_e, 0.0)
assert np.array_equal(base20, sc.base_noise(np.random.default_rng(7), t20, val20, isw20, 0.4, 0.2)), 20
assert np.array_equal(draw20(ex20, 5.5), draw20(ex20, 5.5)), 20
print("20. synth_noise: base noise unchanged by E and the tone; the same draw made twice is identical")

# 21. synth_noise: E of variance e·V_w; the tone A·sin(2π a t + φ) / (W − D), the same in every pixel and band
vE = ((draw20(ex20, 0.0) - base20) ** 2).mean() / (0.2 * (3e-6 + 0.2 * isw20[:, None, :] ** 2)).mean()
tone21 = (draw20(no_e, 5.5) - base20) / isw20[:, None, :]                 # DN, the tone alone
dev21 = float(np.abs(tone21 - tone21[:1, :, :1]).max())
v21 = tone21[0, :, 0].var() / (5.5 ** 2 / 2)
assert abs(vE - 1) <= TOL[21][0] and dev21 <= TOL[21][1] and abs(v21 - 1) <= TOL[21][2], (21, vE, dev21, v21)
print(f"21. synth_noise: E variance {vE:.3f} of e·V_w; tone the same in every pixel and band (within {dev21:.0e} DN), "
      f"variance {v21:.3f} of A²/2")

# 22. stripe_form: along-track mean C for any w; w = 0 gives C
C22, R22 = rng1.normal(size=(30, 12)), 0.3 + 0.1 * rng1.random((30, 50, 12))
assert all(np.allclose(sc.stripe_form(C22, R22, w).mean(1), C22, rtol=1e-5, atol=1e-6) for w in (0.0, 0.36, 1.0)), 22
assert np.allclose(sc.stripe_form(C22, R22, 0.0), C22[:, None, :], rtol=1e-6, atol=1e-7), 22  # float32 output
print("22. stripe_form: along-track mean C for w = 0, 0.36, 1; w = 0 gives C")
print("All tests passed.")