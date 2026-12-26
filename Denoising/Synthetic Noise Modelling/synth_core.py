"""
synth_core: Synthetic noise modelling for the FENIX frame-rate study.

Builds four synthetic cubes, one per core, for each detector (VNIR, SWIR) separately: a known clean scene plus noise
of known size and structure, differing between cores only where frame rate acts.

Contents
    Functions only. The file holds no data; the Synthetic Noise notebook calls the functions and passes the data in.

Usage (Kaggle)
    import fenix_core as fx; fx.setup(); from fenix_core import *
    import noise_core as nc; from noise_core import *
    import synth_core as sc; from synth_core import *

Inputs (passed in by the Synthetic Noise notebook, in the order this file's Sections use them)
    calibration-frames export   noise terms measured on the dark and white frames, the gain-curve check and the
                                pixel-noise correlations. Used to predict the noise of every reading (Section 1), to
                                build the base noise model (Section 2) and to draw the synthetic noise (later
                                Sections).
    smear lengths               each core's along-track blur length, from the Blur Estimation notebook. Used to give
                                each core's clean cube its own blur (Section 1).
    scene cubes                 the real cubes of the four cores. Used to build the truth (Section 1) and to measure
                                the noise the frames miss (Section 3).
    image-estimator export      the noise estimators' readings of the real cubes: checks that read_noise reads as
                                the Image Estimators notebook did (Section 5; Synthetic Noise notebook, Cell 6).
                                The spectral patterns B and the stripe pattern C (Section 1; Image Estimators
                                notebook, Cell 5iii).

Depends on
    noise_core.predict          each reading's predicted noise (used by base_variance, Section 2).
    noise_core Section 10       the stripe functions (clean, basis, project, …): the cleaned real cubes and T_40
                                (Synthetic Noise notebook, Cell 3); project is also used by outside (Section 3).
    noise_core Section 9        the image estimators (scene_matrix, estimate, ms21; used by read_noise, Section 5).

Conventions
    Bands     kept bands only (VNIR 138, SWIR 274).
    Units     reflectance; variances in reflectance² unless marked DN².
    d         draw number: one complete set of random noise for all four cores of a detector (Section 0);
              not k, the number of spectral patterns (Section 1).

Sections of this file (each added with the Synthetic Noise notebook cell that uses it)
    0. Random numbers    repeatable noise draws, shared by the four cores.                 (Cells 5, 6)
    1. Truth             the clean cube of every core (C: noise_core Section 10).          (Cells 3, 6)
    2. Base noise model  the sensor noise of every reading, from the calibration frames.   (Cells 4, 6)
    3. Scene excess      the noise the frames miss (SWIR), measured on the real cubes.     (Cells 5, 6)
    4. Line tone         the tone series added to every line (fit: noise_core Section 1b).  (Cell 6)
    5. Generator         the noise of every synthetic cube; the estimators' reading.       (Cell 6)

References
    Acito, Diani & Corsini 2011, IEEE TGRS 49(4): stripes as a relative offset and gain per detector element.
    Bioucas-Dias & Nascimento 2008, IEEE TGRS 46(8): HySime; signal subspace.
    EMVA 1288 R4.0 General (2021): frame-to-frame correlation.
    EMVA 1288 R4.0 Linear (2021): shot noise; averaging n frames; row variations are temporal.
    Gilroy 2016, MSc thesis [grey literature]: row noise tied to the frame rate.
    Glasserman & Yao 1992, Manag. Sci. 38(6): common random numbers.
    Gow et al. 2007, IEEE TED 54(6): row noise in CMOS image sensors.
    Inamdar et al. 2020, Remote Sens. 12(4): push-broom motion blur.
    Konnik & Welsh 2014, arXiv:1412.4031 [preprint]: photon noise is Gaussian at high counts.
    Langer et al. 2023, Proc. IGARSS: push-broom geometry.
    Mahmood, Robin & Sears 2017, IEEE TGRS 55(3): MR noise estimator.
    Mahmood & Sears 2021, Remote Sens. Lett. 12(10): MS21; noise on FENIX core trays.
    Meola et al. 2011, Appl. Opt. 50(21): reference errors.
    NumPy NEP 19 (2018): random-number stream policy.
    Sandve et al. 2013, PLoS Comput. Biol. 9(10): record random seeds.
    Zhuang & Bioucas-Dias 2018, IEEE JSTARS 11(3): FastHyDe; projected cubes as clean references.
    Zhuang & Ng 2023, IEEE TNNLS 34(8): FastHyMix; whitening before subspace learning.
"""

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# 0. Random numbers: repeatable noise draws, shared by the four cores.
#
# Why: a score on one synthetic noise cube is partly luck. Repeating it with independent noise cubes ('draws') shows
#      how much the score varies by chance.
#
# Model:
#   Draw    draw d is one complete set of random noise for one detector; different d → independent noise.
#   Shared  the four cores of a draw get the same random values, so their noise differs only through frame rate.
#           This reduces the variance of the differences between cores (common random numbers), provided their
#           results move together (checked in Synthetic Noise notebook, Cell 6).
#   Seed    every draw starts from a fixed seed, so it can be made again exactly with the same NumPy version
#           (recorded by the notebook).
#
# Returns: draw_rng(det, d), the generator of draw d.
# Used in: Synthetic Noise notebook, Cells 5 (reference draws) and 7 (synthetic draws).
# ----------------------------------------------------------------------------------------------------------------------

SEED_GEN = 20261204                    # first part of every draw's seed
DET_ID = {"VNIR": 1, "SWIR": 2}        # second part: VNIR and SWIR get different random numbers


def draw_rng(det, d):
    """Random-number generator of draw d for detector det. Calling it again with the same (det, d) gives exactly the
    same numbers; all four cores of a draw use it."""
    return np.random.default_rng([SEED_GEN, DET_ID[det], int(d)])


# ----------------------------------------------------------------------------------------------------------------------
# 1. Truth: the clean cube of every core.
#
# Why: real cubes have no noise-free version, so there is nothing to score a denoiser against. The synthetic cube of
#      core n is
#
#          Y_n = T_n + S_n + N_n
#
#      with T_n its clean cube (the missing truth), S_n the stripes (from the stripe pattern C) and N_n the noise
#      (later Sections).
#
# Data: the scene cubes of the four cores (noise_core.scene_cube); B and C from the Image Estimators export.
#
# Model (in build order):
#   T_40  Core 40's clean cube: each spectrum rebuilt from the scene's k main spectral patterns B, found by HySime
#         after whitening (each band divided by its noise level). Keeps the scene, drops most of the noise.
#   C     stripe pattern: what that rebuild leaves out, averaged along the track, then over the four cores.
#         B and C are measured in the Image Estimators notebook (Cell 5iii; noise_core Section 10) and read from its
#         export.
#   T_n   core n's clean cube: T_40 with core n's motion blur in place of Core 40's. The blur is a box of length ℓ
#         (lines), so the re-blur filter at frequency f (cycles/line) is
#
#          H_n(f) = sinc(ℓ_n f) / sinc(ℓ_40 f)
#
#         H_n < 1 blurs (Cores 50, 60); H_n > 1 sharpens (Core 30). Grounding: the box (Inamdar et al. 2020, Eq. 3);
#         ℓ in lines = speed × integration time ÷ line pitch (Langer et al. 2023, Eq. 1 and the line pitch above it;
#         the line pitch is assumed the same in every core);
#         slit and optics cancel in the ratio, as blurs convolve (Inamdar et al. 2020, Eq. 6) and are the same in every
#         core.
#
# Steps (aim: T_40, T_n, and how much noise T_40 still holds)
#
#   1. T_40 (notebook; noise_core clean, project).              1. Core 40's cube cleaned as in the Image Estimators
#                                                                  notebook, then rebuilt from B.
#                                                               Why: the scene lies in a few patterns, the noise in
#                                                                  all of them, so the rebuild keeps the scene and
#                                                                  drops most of the noise.
#
#   2. Leftover (inv_white, noise_cov, leftover).               1. Share of each band's predicted noise kept in
#                                                                  T_40, from the noise covariance between bands
#                                                                  (exact for that covariance; no random draw).
#                                                               Why: T_40 is the truth denoisers are scored against;
#                                                                  the noise it keeps is an error of that truth.
#
#   3. Re-smear (smear, smear_gain).                            1. T_n: H_n applied along the track (FFT; the cube
#                                                                  is mirrored first, so its ends do not wrap round).
#                                                               2. smear_gain: how much the re-smear changes the
#                                                                  power of noise that varies from line to line;
#                                                                  > 1 means sharpening.
#                                                               Why: the smear is part of the scene each core
#                                                                  records, so each clean cube carries its own; the
#                                                                  leftover is re-smeared with it, so smear_gain
#                                                                  shows how much it differs between cores.
#
# Returns (in step order):
#   inv_white: 1 / (W − D).
#   noise_cov: band covariance.
#   leftover: share per band.
#   smear: cube.
#   smear_gain: (mean |H|², max |H|).
#
# Used in: Synthetic Noise notebook, Cell 3 (inv_white also in Cells 5–7).
# ----------------------------------------------------------------------------------------------------------------------


def inv_white(s):
    """1 / (W − D) per column and kept band (x, L): multiplies DN into R; 0 at dead elements (W − D ≤ 0)."""
    sW = np.asarray(s["sW"], np.float64)[:, np.asarray(s["keep"])]
    return np.where(sW > 0, 1 / np.where(sW > 0, sW, 1.0), 0.0)


def noise_cov(V, ok, r, isw):
    """Noise covariance between bands, averaged over readings (L, L; R²); readings outside ok count as noise-free.
    Diagonal: each band's mean predicted variance V. Off the diagonal: the line offset r (DN²), the only part of the
    predicted noise shared by all bands, converted to R through isw and weighted by the share of valid lines of each
    column and band (approximate: treats two bands' validity as independent). Neighbouring-band correlation is left
    out: it is ≈ 0 on our frames (Calibration Frames notebook, Cell 7)."""
    A = isw * ok.mean(1)
    C = r * (A.T @ A) / len(A)
    np.fill_diagonal(C, np.where(ok, V, 0).reshape(-1, V.shape[-1]).mean(0))
    return C


def leftover(B, cov):
    """Share of each band's noise that survives the projection, i.e. stays in T_40: diag(O Σ Oᵀ) / diag(Σ), with
    O = S E Eᵀ S⁻¹ the projection and Σ = cov. Exact for the given covariance; no random draw."""
    E, s = B
    O = (s[:, None] * E) @ (E.T / s[None, :])
    return np.einsum("ij,jk,ik->i", O, cov, O) / np.diag(cov)


def smear(c, ell_to, ell_from=0.0):
    """Cube c (x, line, …) with its along-track smear changed from length ell_from to ell_to (lines):
    H(f) = sinc(ell_to f) / sinc(ell_from f), applied by FFT. The cube is mirrored first, so its ends do not wrap
    round. ell_from < 2: sinc(ell_from f) has no zero up to 0.5 cycles/line."""
    assert 0 <= ell_from < 2, f"ell_from = {ell_from}: H divides by zero below 0.5 cycles/line"
    T = c.shape[1]
    p = np.concatenate([c, c[:, ::-1]], axis=1)
    f = np.fft.rfftfreq(2 * T)
    H = (np.sinc(ell_to * f) / np.sinc(ell_from * f)).reshape((1, -1) + (1,) * (c.ndim - 2))
    return np.fft.irfft(np.fft.rfft(p, axis=1) * H, n=2 * T, axis=1)[:, :T]


def smear_gain(ell_to, ell_from, n=2001):
    """(mean |H|², max |H|) over 0–0.5 cycles/line. Mean |H|²: factor by which the re-smear scales the power of noise
    that is random from line to line; max |H| > 1 means sharpening."""
    assert 0 <= ell_from < 2, f"ell_from = {ell_from}: H divides by zero below 0.5 cycles/line"
    f = np.linspace(0, 0.5, n)
    H = np.sinc(ell_to * f) / np.sinc(ell_from * f)
    return float((H ** 2).mean()), float(np.abs(H).max())


# ----------------------------------------------------------------------------------------------------------------------
# 2. Base noise model: the sensor noise of every synthetic reading, from the calibration frames.
#
# Why: the noise a reading carries from the sensor alone. Every term is measured on the dark and white frames
#      (Calibration Frames notebook); none is fitted to the scene. Later Sections add what the frames cannot show
#      (SWIR scene excess, SWIR tone).
#
# Data: the calibration export (noise_calib/): each term per pixel and band, the gain-curve check (one-curve), the
#       pixel-noise correlations; the clean cubes of Section 1.
#
# Model: in reflectance R = (y − D)/(W − D), with s_W = W − D,
#
#          N_n = [ε_pix + ε_shot + r(t) + r_λ(t)] / s_W  −  (1 − R)·δD / s_W  −  R·δW_n / s_W
#
#   ε_pix     pixel noise (dark frames), per pixel and band.
#   ε_shot    shot noise at the reading's signal s = s_W·R: VNIR K·s, SWIR the binned curve v(s); each band × its
#             group's measured ratio to that curve.
#   r, r_λ    line offsets: shared by all bands of a line, and per band.
#   δD, δW_n  dark- and white-reference errors, fixed per pixel and band; δW_n shrinks as 1/n_w.
#   All terms Gaussian, zero-mean and independent of each other; pooled over the four runs, except δW_n.
#   Correlations of the pixel noise:
#     across track    ρ_k = a·φ^k, between pixels k apart
#     along track     ρ_t, between successive lines
#     between bands   none (≈ 0 on the frames); bands share only the line offset r
#
# Steps (aim: the variance of each term at every reading, and how the pixel noise is correlated)
#
#   1. Shot-noise shape (group_factor).                         1. The kept bands are split into equal consecutive
#                                                                 groups, as in noise_core.one_curve.
#                                                               2. Each band gets its group's measured ratio to the
#                                                                 shot-noise curve (one-curve check, mean over the
#                                                                 four runs): its correction factor.
#                                                               Why: one curve does not fit every SWIR band group;
#                                                                 without the factor, their shot noise would be
#                                                                 too small or too large.
#
#   2. Variances (base_variance).                               1. noise_core.predict is evaluated at a clean cube
#                                                                 R = T_n + S_n instead of the real readings.
#                                                               2. Core 40's geometry (W − D, fill and saturation
#                                                                 masks) is used for every core.
#                                                               3. The shot noise of each band is multiplied by its
#                                                                 factor from step 1.
#                                                               Why: these variances size every noise term of the
#                                                                 synthetic cubes. The clean signal makes the noise
#                                                                 follow what each core records, smear included;
#                                                                 one geometry keeps the cores paired; predict is
#                                                                 the prediction already compared with the real
#                                                                 cubes (Image Estimators notebook).
#
#   3. Correlations (fit_xcorr, ar1, pix_field).                1. fit_xcorr: a and φ of ρ_k = a·φ^k, fitted by least
#                                                                 squares to the dark-frame correlations across the
#                                                                 track (a in closed form, φ on a grid).
#                                                               2. ar1: a stationary AR(1) field, the building block
#                                                                 of the correlated fields.
#                                                               3. pix_field: a unit-variance random field for the
#                                                                 pixel noise, correlated across the track (a, φ)
#                                                                 and between successive lines (ρ_t).
#                                                               Why: the variances say how large the noise is, not
#                                                                 how neighbouring readings relate; denoisers and
#                                                                 noise estimators rely on that, so the synthetic
#                                                                 noise must be correlated as the real noise is.
#
# Returns: group_factor: correction factor per band.
#          base_variance: (variances, valid); variances = dict(pix, shot, line, dD, dW) per reading, R², float32;
#                         valid = the readings predict uses.
#          fit_xcorr: (a, φ).
#          ar1, pix_field: unit-variance random fields.
# Used in: Synthetic Noise notebook, Cell 4 (variances, correlation fit) and Cell 6 (noise draws).
# ----------------------------------------------------------------------------------------------------------------------


def group_factor(ratios, L):
    """Factor per band (L,): group g's ratio ratios[g] on each of its bands. Groups as noise_core.one_curve: the L
    kept bands split into len(ratios) equal consecutive parts (np.array_split)."""
    f = np.empty(L)
    for r, g in zip(ratios, np.array_split(np.arange(L), len(ratios))):
        f[g] = r
    return f


def base_variance(det, pool, pW, s0, R, factor=None, chunk=128):
    """(terms, valid) for a clean cube R (x, line, kept band) on the geometry of scene cube s0 (Core 40).
    terms: variance of each part, dict(pix, shot, line, dD, dW), R², float32: noise_core.predict evaluated at R
    instead of at the real readings; shot noise of each band × factor (None: 1). valid: the readings predict uses
    (s0's valid elements, not filled, not saturated)."""
    from noise_core import predict
    k, sW = np.asarray(s0["keep"]), np.asarray(s0["sW"], np.float64)
    Rf = np.zeros(R.shape[:2] + k.shape, np.float32)                  # all bands of the detector, as predict expects
    Rf[:, :, k] = R
    s = dict(R=Rf, DN=(Rf * sW[:, None, :]).astype(np.float32), sW=sW, keep=k, fill=s0["fill"], sat=s0["sat"])
    terms, valid = {}, []
    for a in range(0, R.shape[1], chunk):
        t, v = predict(det, pool, pW, s, "R", lines=slice(a, a + chunk))
        for key, x in t.items():
            terms.setdefault(key, []).append(np.nan_to_num(x[:, :, k]).astype(np.float32))
        valid.append(v[:, :, k])
    terms = {key: np.concatenate(x, 1) for key, x in terms.items()}
    if factor is not None:
        terms["shot"] *= np.asarray(factor, np.float32)
    return terms, np.concatenate(valid, 1)


def fit_xcorr(lags, rho, step=1e-3):
    """(a, φ) of ρ_k = a·φ^k, least squares over lags k and correlations rho: for each φ on a grid (0, 1), the best a
    in closed form, a = Σ ρ_k φ^k / Σ φ^2k; a ≥ 0."""
    lags, rho = np.asarray(lags, float), np.asarray(rho, float)
    phi = np.arange(step, 1, step)[:, None]
    p = phi ** lags
    a = np.clip((p * rho).sum(1) / (p ** 2).sum(1), 0, None)
    i = int(np.argmin(((a[:, None] * p - rho) ** 2).sum(1)))
    return float(a[i]), float(phi[i, 0])


def ar1(z, phi, axis):
    """Stationary unit-variance AR(1) along axis, made from a unit-variance white field z: x₀ = z₀,
    x_i = φ·x_{i−1} + √(1 − φ²)·z_i; correlation φ^k between elements k apart."""
    z = np.moveaxis(z, axis, 0)
    x, c = np.empty_like(z), np.sqrt(1 - phi ** 2)
    x[0] = z[0]
    for i in range(1, len(z)):
        x[i] = phi * x[i - 1] + c * z[i]
    return np.moveaxis(x, 0, axis)


def pix_field(rng, shape, xc=None, rho_t=0.0):
    """Unit-variance Gaussian field (x, line, band) for the pixel noise, with the measured correlations: a·φ^k between
    pixels k apart across the track (xc = (a, φ); None: independent), and rho_t between successive lines (MA(1),
    |rho_t| < 0.5). Separable: ρ(Δx, Δt) = ρ_x(Δx)·ρ_t(Δt)."""
    X, T, L = shape
    z = rng.standard_normal((X, T + 1, L), dtype=np.float32)          # one extra line for the MA(1)
    if xc is not None:
        a, phi = xc
        z = np.sqrt(1 - a) * z + np.sqrt(a) * ar1(rng.standard_normal(z.shape, dtype=np.float32), phi, 0)
    c = (1 - np.sqrt(1 - 4 * rho_t ** 2)) / (2 * rho_t) if rho_t else 0.0     # MA(1): c / (1 + c²) = rho_t
    return ((z[:, 1:] + c * z[:, :-1]) / np.sqrt(1 + c ** 2)).astype(np.float32)


# ----------------------------------------------------------------------------------------------------------------------
# 3. Scene excess: the noise the calibration frames miss, measured on the real cubes.
#
# Why: the base model (Section 2) holds only what the frames show. The real cubes may carry more noise (SWIR: the
#      image estimators read it above the prediction, in the part growing with signal). The synthetic cubes must carry
#      it too, or a denoiser would meet less noise in them than in the real cubes.
#
# Data: the cleaned real cubes and Core 40's patterns (Section 1); the base model (Section 2).
#
# Model: excess E = √(e(s)·V)·g, added to the base noise N:
#   V      base-model variance of the reading (Section 2).
#   e(s)   excess share at the reading's signal level s (band-mean reflectance): measured per signal tercile,
#          linear between the tercile medians, flat outside.
#   g      unit-variance Gaussian field, correlated as measured: AR(1) across the track, along the track and between
#          bands (separable).
#   Assumptions: the excess is noise, not scene content outside the patterns; inside the patterns it follows the same
#   band correlation as outside (the scene sits there, so it cannot be measured directly).
#
# Steps (aim: e by signal level, and the three correlations)
#
#   1. Reference (base_noise).                                  1. One base-model draw at the real cube's own
#                                                                  readings: the noise the frames predict there.
#                                                               Why: the excess is what the real cube holds beyond
#                                                                  this draw, so both must cover the same readings.
#
#   2. Outside the patterns (outside).                          1. Real cube and draw both reduced to what lies
#                                                                  outside Core 40's patterns.
#                                                               2. The along-track mean of each pixel and band is
#                                                                  removed from both.
#                                                               Why: step 1 drops the scene; step 2 drops the
#                                                                  stripes C and the reference errors, already
#                                                                  modelled. The same steps act on both, so they
#                                                                  cancel except through the excess.
#
#   3. Excess (excess_stats).                                   1. Lag-1 correlation of the excess (real − draw)
#                                                                  across, along and between bands; between bands
#                                                                  de-projected (deproject).
#                                                               2. Per band: real variance ÷ draw variance − 1,
#                                                                  corrected for the projection (kept_share). Median
#                                                                  over bands; per signal tercile, each with its own
#                                                                  draw variance.
#                                                               Why: correlated noise looks different to a denoiser
#                                                                  than white noise; the projection mixes bands, so a
#                                                                  white excess would read below 0 and a band-
#                                                                  correlated one would read too small without the
#                                                                  corrections; terciles show how it grows with
#                                                                  signal.
#
#   4. For the synthetic cubes (e_level, excess_field).         1. e at each reading's signal level.
#                                                               2. The correlated unit field g.
#                                                               Why: Cell 6 adds E with the measured size and
#                                                                  shape to every synthetic cube.
#
# Returns: base_noise: noise cube (R, float32); outside: cube; excess_stats: dict(e, terciles, level, across, along,
#          bands); deproject: ρ; kept_share: factor per band; e_level: e per pixel; excess_field: unit-variance field.
# Used in: Synthetic Noise notebook, Cells 5 (measure) and 7 (draws).
# ----------------------------------------------------------------------------------------------------------------------

REF_DRAW = 10_000                      # draw numbers from here on: Cell 5's reference draws (Cell 6 uses 0, 1, …)


def base_noise(rng, terms, valid, isw, r, rl, xc=None, rho_t=0.0):
    """One draw of the base model (Section 2) in R (x, line, band), float32; 0 at invalid readings.
    terms: variances from base_variance (pix, shot, dD, dW used; R²); isw: 1 / (W − D) (x, band); r, rl: line-offset
    variance shared by all bands and per band (DN²; SWIR r holds the tone as white noise until Cell 6 models it);
    xc, rho_t: pixel-noise correlations (pix_field).
    Draw order (fixed, so every core of a draw gets the same numbers): pixel field, shot, r, r_λ, δD, δW."""
    X, T, L = terms["pix"].shape
    n = lambda *shape: rng.standard_normal(shape, dtype=np.float32)
    N = pix_field(rng, (X, T, L), xc, rho_t) * np.sqrt(terms["pix"]) + n(X, T, L) * np.sqrt(terms["shot"])
    line = np.sqrt(r) * n(1, T, 1) + np.sqrt(max(rl, 0.0)) * n(1, T, L)            # DN, the same in every pixel
    N += line * isw[:, None, :]
    N += n(X, 1, L) * np.sqrt(terms["dD"]) + n(X, 1, L) * np.sqrt(terms["dW"])           # fixed per pixel and band
    return np.where(valid, N, 0).astype(np.float32)


def outside(Y, B, W):
    """What lies outside the patterns B of cube Y (x, line, band), with the along-track mean of each pixel and band
    removed, over the readings W (bool, same shape); 0 elsewhere."""
    from noise_core import project
    r = Y - project(Y, B)
    mu = (r * W).sum(1, keepdims=True) / np.maximum(W.sum(1, keepdims=True), 1)
    return np.where(W, r - mu, 0.0)


def _lag(a, W, axis):
    """Per band (per band pair for axis 2): mean of a·a one step apart along axis (0 across, 1 along, 2 between
    bands), over readings valid in both."""
    lo = [slice(None)] * 3
    hi = list(lo)
    lo[axis], hi[axis] = slice(None, -1), slice(1, None)
    w = W[tuple(lo)] & W[tuple(hi)]
    s = (a[tuple(lo)] * a[tuple(hi)] * w).sum((0, 1))
    return s / np.maximum(w.sum((0, 1)), 1)


def deproject(stat, ex, nv, B, grid=np.linspace(-0.6, 0.95, 156)):
    """Between-band correlation ρ of the excess before projection, from the measured one (stat). Model: excess
    covariance D^½ R(ρ) D^½, R(ρ) = ρ^|i−j|, D = measured excess variances ex; projected outside the patterns
    (P = I − S E Eᵀ S⁻¹) and read as excess_stats does; the grid value closest to stat."""
    E, s = B
    P = np.eye(len(s)) - (s[:, None] * E) @ (E.T / s[None, :])
    d = np.sqrt(np.clip(ex, 1e-30, None))
    i = np.arange(len(s))
    w = np.sqrt(nv[1:] * nv[:-1])

    def read(rho):
        C = P @ (d[:, None] * rho ** np.abs(i[:, None] - i[None, :]) * d[None, :]) @ P.T
        v = np.clip(np.diag(C), 0, None)
        return (np.diag(C, 1) / w).sum() / (np.sqrt(v[1:] * v[:-1]) / w).sum()

    return float(grid[np.argmin([abs(read(rho) - stat) for rho in grid])])


def kept_share(B, rho):
    """Per band: share of white noise kept outside the patterns ÷ share of an excess with band correlation ρ^|i−j|
    kept there (both with the noise's band profile s of B). Multiplies a measured excess share back to its full size."""
    E, s = B
    P = np.eye(len(s)) - (s[:, None] * E) @ (E.T / s[None, :])
    i = np.arange(len(s))
    kept = lambda C: np.einsum("ij,jk,ik->i", P, C, P) / np.diag(C)
    return kept(np.diag(s ** 2)) / kept(s[:, None] * rho ** np.abs(i[:, None] - i[None, :]) * s[None, :])


def excess_stats(Y, N, B, W, terciles=3):
    """Excess of cube Y over the base-model draw N (both x, line, band; same readings W), outside the patterns B:
    the lag-1 correlations of the excess across, along and between bands (de-projected), then e (median over bands
    of real ÷ draw variance − 1, corrected by kept_share) overall and per signal tercile, with each tercile's median
    band-mean level."""
    r, n = outside(Y, B, W), outside(N, B, W)
    var = lambda a, w: (a * a * w).sum((0, 1)) / np.maximum(w.sum((0, 1)), 1)
    nv = var(n, W)
    ex = var(r, W) - nv
    out = {}
    for name, ax in (("across", 0), ("along", 1)):
        out[name] = float(((_lag(r, W, ax) - _lag(n, W, ax)) / nv).sum() / (ex / nv).sum())
    e_ = np.clip(ex / nv, 0, None)
    stat = ((_lag(r, W, 2) - _lag(n, W, 2)) / np.sqrt(nv[1:] * nv[:-1])).sum() / np.sqrt(e_[1:] * e_[:-1]).sum()
    out["bands"] = deproject(stat, ex, nv, B)
    c = kept_share(B, out["bands"])
    out["e"] = float(np.median(c * ex / nv))
    level = Y.mean(2)
    m = W.any(2)
    q = np.quantile(level[m], np.linspace(0, 1, terciles + 1))
    out["terciles"], out["level"] = [], []
    for lo, hi in zip(q[:-1], q[1:]):
        w = W & ((level >= lo) & (level <= hi))[:, :, None]
        out["terciles"].append(float(np.median(c * (var(r, w) / var(n, w) - 1))))
        out["level"].append(float(np.median(level[m & (level >= lo) & (level <= hi)])))
    return out


def e_level(level, levels, e):
    """Excess share at each signal level: linear between the tercile medians (levels, e), flat outside."""
    return np.interp(level, levels, e).astype(np.float32)


def excess_field(rng, shape, across, along, bands):
    """Unit-variance Gaussian field (x, line, band) with lag-k correlations across^k, along^k and bands^k on its three
    axes (separable AR(1), Section 2's ar1)."""
    g = rng.standard_normal(shape, dtype=np.float32)
    for axis, phi in ((0, across), (1, along), (2, bands)):
        g = ar1(g, phi, axis)
    return g


# ----------------------------------------------------------------------------------------------------------------------
# 4. Line tone: the tone series added to every line of a synthetic cube.
#
# The tone itself (f₀, amplitude A, white rest, each core's alias a_n) is measured on the dark frames in the
# Calibration Frames notebook (Cell 3b; noise_core Section 1b) and read from its export (tone.json).
#
# Model: in DN, the tone part of the line offset shared by all bands of line t is
#
#          r_tone(t) = A·sin(2π a_n t + φ),     φ random per draw, shared by the cores of a draw.
#
# Returns: tone_line: the tone series (DN).
# Used in: Synthetic Noise notebook, Cell 6 (draws; × 1/(W − D) into reflectance).
# ----------------------------------------------------------------------------------------------------------------------


def tone_line(T, a, A, phase):
    """Tone series of T lines (DN): A·sin(2π a t + phase)."""
    return A * np.sin(2 * np.pi * a * np.arange(T) + phase)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Generator: the noise of every synthetic cube, and how the noise estimators read a cube.
#
# Why
# - The noise has three parts, each modelled on its own:
#     base noise     from the dark and white frames
#     scene excess   from the real SWIR cubes
#     line tone      from the dark frames
# - This Section adds them into the full noise of one synthetic cube, one draw at a time.
# - Every core of a draw gets the same random numbers, so the synthetic cores differ only where frame rate acts.
# - It also reads a cube as the image estimators do, so synthetic and real cubes can be compared.
#
# Data (per detector)
# - variances      of every base-noise term at every reading: pixel noise, shot noise, dark- and white-reference
#                  errors (white: per core), at the core's clean signal R = T_n + S_n (base_variance).
# - line offsets   variance r of the offset shared by all bands of a line; r_λ of the offset per band (DN²).
# - correlations   pixel noise across the track, a·φ^k, and between successive lines, ρ_t (VNIR only).
# - excess         excess share e per signal tercile; its lag-1 correlations across the track, along it and between
#                  bands (SWIR only).
# - tone           amplitude A (DN); alias a_n at each core's frame rate (SWIR only).
#
# Model
# - The noise of core n in draw d, in R:
#
#          N_n = N_base + E + N_tone
#
# - N_base, base noise (base_noise):
#
#          N_base = [ε_pix + ε_shot + r(t) + r_λ(t)] / (W − D)  −  (1 − R)·δD / (W − D)  −  R·δW_n / (W − D)
#
#     - every term zero-mean Gaussian, with its variance at R = T_n + S_n;
#     - ε_pix correlated across the track and between lines; δD and δW_n fixed along the track;
#     - SWIR: r(t) is only the white rest of the line offset (the line variance the tone does not explain); the tone
#       itself is N_tone.
#
# - E, scene excess (SWIR only):
#
#          E = √(e(s) · V_w) · g,     V_w = pix + shot + r_λ / (W − D)²
#
#     - e(s): excess share at the pixel's signal level s (band-mean R); linear between the three tercile values
#       measured on the real cubes, flat outside.
#     - V_w: the part of the base variance that is white between bands.
#     - g: unit-variance Gaussian field with the measured lag-1 correlations across the track, along it and between
#       bands (separable AR(1); excess_field).
#     - Why V_w: e was measured against exactly this part. There, the along-track mean removed δD and δW, and the
#       projection onto the scene's spectral patterns removed r (the same DN in every band lies inside them).
#
# - N_tone, line tone (SWIR only):
#
#          N_tone = A · sin(2π a_n t + φ) / (W − D)
#
#     - the same in every pixel and band of line t;
#     - φ uniform on [0, 2π), the same in every core of a draw.
#
# - VNIR: N_n = N_base (excess below 0.05 of the base variance; no tone in its dark frames).
#
# - S_n, stripes (stripe_form), in the same columns in every core:
#
#          S_n = C · (1 + w·(R / R̄ − 1)),     R = T_n + C,  R̄ its along-track mean
#
#     - w = 0: a fixed offset; w = 1: a gain, ∝ R (Acito et al. 2011, Eq. 4); w measured in Cell 6, step 1.
#
# Steps
# 1. Draw (synth_noise)
#    - Base noise, then the excess field, then the tone phase, always in this order.
#    - Why: draw_rng(det, d) starts every core of draw d from the same seed, so a fixed order gives them the same
#      random numbers; adding E or the tone never changes the base noise's numbers.
#
# 2. Read (as_scene, read_noise)
#    - as_scene: a cube placed on a scene cube's geometry (W − D, kept bands, masks).
#    - read_noise: MR variance and MS21 share growing with signal, per band; MR correlation of neighbouring bands,
#      per pair; computed as in the Image Estimators notebook (noise_core Section 9).
#    - Why: the same reading on a synthetic and a real cube shows whether the estimators, and denoisers that
#      estimate the noise this way, see them alike.
#
# Returns
# - synth_noise   noise cube (x, line, band), R, float32.
# - as_scene      scene cube dict.
# - read_noise    dict(mr, share, rho1).
# - stripe_form   stripes S_n (x, line, band), R, float32.
#
# Used in
# - Synthetic Noise notebook, Cells 6 (draws, validation) and 7 (export: the recipe check).
# - Denoising notebook (draws).
# ----------------------------------------------------------------------------------------------------------------------


def synth_noise(rng, terms, valid, isw, level, r, rl, xc=None, rho_t=0.0, excess=None, tone=None):
    """One draw of the noise N_n of a synthetic cube (x, line, band), in R, float32; 0 at invalid readings.
        rng           draw_rng(det, d): the same for every core of draw d.
        terms, valid  variances and valid readings from base_variance, at R = T_n + S_n.
        isw           1 / (W − D) (x, band).
        level         signal level s per pixel (x, line; band-mean R), for e(s).
        r, rl         line-offset variances (DN²): shared by all bands (SWIR: the tone's white rest); per band.
        xc, rho_t     pixel-noise correlations (pix_field).
        excess        dict(levels, e, across, along, bands): tercile levels and e, three correlations; or None.
        tone          (a_n, A): alias (cycles/line) and amplitude (DN), or None (no tone).
    Draw order (fixed): base noise, excess field, tone phase."""
    w = np.asarray(isw, np.float32)[:, None, :]
    N = base_noise(rng, terms, valid, isw, r, rl, xc, rho_t)
    if excess is not None:
        g = excess_field(rng, N.shape, excess["across"], excess["along"], excess["bands"])
        Vw = terms["pix"] + terms["shot"] + np.float32(max(rl, 0.0)) * w ** 2
        N += np.sqrt(e_level(level, excess["levels"], excess["e"])[:, :, None] * Vw) * g
    if tone is not None:
        a, A = tone
        N += tone_line(N.shape[1], a, A, rng.uniform(0, 2 * np.pi)).astype(np.float32)[None, :, None] * w
    return np.where(valid, N, 0).astype(np.float32)


def as_scene(s, cube):
    """Scene cube s with its readings replaced by cube (x, line, kept band; R): the same geometry (W − D, kept bands,
    fill and saturation masks), for functions that take a scene cube (variance, read_noise)."""
    k, sW = np.asarray(s["keep"]), np.asarray(s["sW"], np.float64)
    R = np.zeros(cube.shape[:2] + k.shape, np.float32)
    R[:, :, k] = cube
    return dict(s, R=R, DN=(R * sW[:, None, :]).astype(np.float32))


def read_noise(cube, s, ok):
    """The image estimators' reading of cube (x, line, kept band; R) on the geometry of scene cube s, statistic mask
    from ok (noise_core.scene_matrix): mr, MR noise variance per band; share, MS21 share growing with signal per band,
    a·s̄ / (a·s̄ + b); rho1, MR correlation of neighbouring bands per pair."""
    from noise_core import scene_matrix, estimate, ms21
    X, M, _ = scene_matrix(as_scene(s, cube), "R", ok)
    e, m = estimate(X, M), ms21(X, M)
    return dict(mr=e["mr"], share=m["ms_t"] * m["ms_s"] / (m["ms_t"] * m["ms_s"] + m["ms_n"]),
                rho1=e["mr_cov"][1] / np.sqrt(e["mr"][:-1] * e["mr"][1:]))


def stripe_form(C, R, w):
    """Stripes S_n (x, line, band) of form w from the stripe pattern C (x, band) and R = T_n + C (x, line, band):
    C · (1 + w·(R / R̄ − 1)), R̄ the along-track mean of R (≥ 0.02); along-track mean C for every w, w = 0 gives C.
    w = 0: fixed stripes; w = 1: stripes ∝ R (as a white-reference error, R·δW).
    Used in Cell 6 (Y_n = T_n + S_n + N_n)."""
    Rb = np.clip(R.mean(1, keepdims=True), 0.02, None)
    return (C[:, None, :] * (1 + w * (R / Rb - 1))).astype(np.float32)