"""
noise_core: 'Noise estimation' for the FENIX frame-rate study, using:

(i) calibration frames (dark, white)
(ii) scene (image-based estimators)

Noise functions are defined only here, the noise notebooks call them as needed.
All inputs (frames, masks) come from 'fenix_core', and calibration frames 'export cell'.

Usage (Kaggle)
    import fenix_core as fx; fx.setup(); from fenix_core import *     
    import noise_core as nc; from noise_core import *

Conventions
    n, det, ARRAYS, INT  as in fenix_core.
    Axes   calibration frames (x, t, band): cross-track pixel, frame, band. 
    Bands  448 (frames), 412 (image based); VNIR and SWIR always handled separately.
    Masks  'bad pixels' (defect_mask) and edge pixels (x = 0, 383) left out as NaN.
    Units  DN; σ² per reading (DN²), reflectance (unitless).
    Cache  each result is computed once (Sections 1-7).
Sections
    1. Dark frames           dark noise: total temporal = 'pixel' and line offsets; pixel frame-to-frame correlation
                             ρ₁ (cached).
   1b. Line tone             the periodic part of the frame offset (SWIR ≈ 33.5 Hz) and its alias at each frame rate.
    2. White frames          white noise: total temporal = 'pixel' (dark + shot), line (dark, lamp flicker), column
                             (spectrum) terms, drift removed (cached).
    3. Gain                  photon transfer: shot noise vs signal; K (VNIR), binned curve v(s) (SWIR) (cached).
    4. References            noise left in the dark and white references (along-track stripes in R) (cached).
    5. Band correlation      pixel noise shared between neighbouring bands (cached).
    6. Pixel correlation     pixel noise shared between neighbouring pixels across the track (cached).

    7. Scene cubes           input of the image-based estimators: filled R and dark-subtracted DN on the crop (cached).
    8. Sensor-noise pred.    sensor noise of every scene reading predicted from the calibration-frame export.
    9. Image estimators      CR (HySime), MR, HYNPE, Mahmood & Sears split: noise from the scene cube alone.
   10. Stripes             stripe pattern C shared by the cores, outside the scene's spectral patterns (HySime).

Refs
    EMVA 1288 Release 4.0 General and Linear (2021); Meola et al. 2011; Foi et al. 2007, 2008; Zhang et al. 2022.

"""

import warnings
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

import fenix_core as fx


def _frozen(out):
    """Make the arrays of a cached result read-only, also in nested dicts (see Conventions, Cache)."""
    for v in out.values():
        if isinstance(v, np.ndarray):
            v.flags.writeable = False
        elif isinstance(v, dict):
            _frozen(v)
    return out

# ----------------------------------------------------------------------------------------------------------------------
# 1. Dark frames: how 'noisy each pixel is with no light'.
#
# Data
#   x = 382 cross-track pixels, λ = 174 (VNIR), 274 (SWIR) bands.
#   T = 50 frames.
#   t = frame number, along the track.
#   a = array (x, t, λ), in DN.
#
# Model: each reading y(x,λ,t) is a sum of four parts:
#   μ(x,λ)   pixel offset      fixed per pixel, the same in all 50 frames; not noise, removed first.
#   r(t)     frame offset      one number per frame, added to every pixel and band of that frame.
#   r_λ(t)   band offset       one number per frame and band, added to every pixel of that band.
#   n(x,λ,t) pixel noise       each pixel's own random change from frame to frame.
# - Meola et al. 2011, Eq. 4 has only μ + n; r and r_λ follow EMVA General §4.3 ("row variations are caused by temporal
#   variations from row to row").
#
# Steps (N_x = valid pixels in a band; N_λ = number of bands)
#   1. e = y − (pixel's 50-frame mean)                             removes μ; 'e' holds only r + r_λ + n.
#   2. s2T = variance of 'e' about the 50 frames mean per pixel    TOTAL dark noise (EMVA General Eq. 57).
#
#   3. c(t,λ) = mean of 'e' over the pixels of a 'band frame'      the 'line offset' of each frame in each band:
#                                                                  c = r + r_λ + (a small leftover of n, 1/N_x).
#
#   4. s2 = variance of (e − c) over frames, × N_x/(N_x − 1)      'PIXEL noise' n: what is left after removing the
#                                                                  line offset; the factor adds back the 1/N_x of
#                                                                  n that step 3 removed.
#
#   5. Split the line offset 'c' into its two parts:
#                                                                  Variance of r:
#      5a. s2_r  = variance of r                                   1. Average c over all bands: r stays whole; r_λ and
#                                                                     pixel noise shrink to 1/N_λ.
#                                                                  2. Take its variance over frames.
#                                                                  3. Subtract the small r_λ + pixel-noise remainder.
#
#      5b. s2_rl = variance of c − s2_r − (mean s2)/N_x            Variance of r_λ, per band:
#                                                                  1. Take the band's line variance (variance of c).
#                                                                  2. Subtract the shared frame part (s2_r).
#                                                                  3. Subtract the pixel noise left in the band mean
#                                                                     ((mean s2)/N_x).
#
#      5c.   s2_rl_pool = mean of s2_rl over bands, clipped at 0   The reported r_λ value: one number per run and
#                                                                  detector. Why: per-band values are too noisy with
#                                                                  50 frames (SWIR: half come out negative).
#
#   6. ρ₁: is a pixel's noise in one frame independent of the next?
#      Frame pairs 1 − 2, 3 − 4, …: the pixel offset cancels; each pair's mean over the pixels is removed (r, r_λ),
#      so only pixel noise remains. Its variance (EMVA General Eq. 18) ÷ [(1 − 1/N_x)·σ²_pix] = 1 − ρ₁;
#      independent frames give ρ₁ = 0.
#
# Returns: dict(mu, s2T, s2, s2_r, s2_rl, s2_rl_pool, rho1, rho1_se, T, res). Units DN² (mu, res in DN). Cached.
#          res (x, t, λ) = e − c: the frames with μ, r and r_λ removed, i.e. each pixel's own noise; used by
#          Sections 5–6.
# Refs: EMVA 1288 R4.0 General (2021) §2.3 Eq. 18, §4.3, §8.2 Eq. 57; Meola et al. 2011, Appl. Opt. 50(21), Eq. 4.
# ----------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def dark_noise(n, det):
    """Dark noise of core n, detector det (DN²): total, pixel and line parts, ρ₁, and the cleaned frames."""
    # Data: dark frames, bad pixels as NaN
    ok = ~np.asarray(fx.defect_mask(det))[fx.INT]                                        # valid pixels (x, λ)
    a = np.where(ok[:, None], np.asarray(fx.dark(n, det)[fx.INT], np.float64), np.nan)  # y (x, t, λ)
    nx, T, nb = ok.sum(0), a.shape[1], a.shape[2]                                        # N_x per band, T, N_λ
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                 # all-NaN bad pixels
        # 1. Remove the pixel offset μ
        mu = np.nanmean(a, 1)
        e = a - mu[:, None]
        # 2. Total dark noise
        s2T = np.nanvar(e, 1, ddof=1)
        # 3. Line offset of each band in each frame
        c = np.nanmean(e, 0)                                                            # (t, λ)
        # 4. Pixel noise: what is left after removing the line offset
        s2 = np.nanvar(e - c[None], 1, ddof=1) * nx / (nx - 1)
        # 5. Split the line offset into frame (r) and band (r_λ) parts
        vc = c.var(0, ddof=1)                                                           # line variance per band
        s2_r = (nb * c.mean(1).var(ddof=1) - vc.mean()) / (nb - 1)
        s2_rl = vc - s2_r - np.nanmean(s2, 0) / nx
        # 6. Frame-to-frame correlation of the pixel noise (Eq. 18 on frame pairs)
        d = a[:, 0:2 * (T // 2):2] - a[:, 1:2 * (T // 2):2]                           # (x, T/2, λ)
        eq18 = np.mean(0.5 * np.nanmean(d ** 2, 0) - 0.5 * np.nanmean(d, 0) ** 2, 0)  # per band
        q = eq18 / ((1 - 1 / nx) * np.nanmean(s2, 0))                                   # 1 − ρ₁ per band
    out = dict(mu=mu, s2T=s2T, s2=s2, s2_r=float(s2_r), s2_rl=s2_rl, s2_rl_pool=max(float(s2_rl.mean()), 0.0),
               rho1=float(1 - q.mean()), rho1_se=float(q.std(ddof=1) / np.sqrt(nb)), T=T,
               res=e - c[None])                                                     # frames with μ, r, r_λ removed
    return _frozen(out)

# ----------------------------------------------------------------------------------------------------------------------
# 1b. Line tone: the periodic part of the frame offset r(t), and its alias at each frame rate.
#
# Data
#   The dark frames of each core (T = 50), each pixel's mean removed (e, Section 1).
#
# Model: in SWIR, most of the frame offset r(t) (Section 1) is a tone at a fixed frequency f₀ (Calibration Frames,
#        Cell 3b). For line t, in DN:
#
#          r(t) = A·sin(2π a_n t + φ) + w(t),     a_n = |((f₀ / fps_n + ½) mod 1) − ½|   (cycles/line)
#
#   f₀     tone frequency (Hz), the same in every core.
#   A      amplitude, the same in every pixel and band (mean over the cores fitted).
#   a_n    alias: the stripe frequency along the track in core n. One frame is one line, so from line to line the
#          tone advances f₀ / fps_n cycles. Whole cycles are invisible; only the remainder shows, folded into 0–0.5.
#          Example: 33.56 Hz at 35.21 fps advances 0.953 cycles per line, seen as 0.047: a stripe every 21 lines.
#          Each frame rate thus gives the same tone its own stripe period, which white line noise would miss.
#   φ      phase, random in each synthetic draw.
#   w(t)   white rest: the part of r(t) the tone does not explain, variance σ²_r·(1 − R²).
#
# Steps (aim: f₀, A and the white rest)
#
#   1. Line series (in the notebook).                           Each frame averaged over its valid pixels and bands.
#                                                               Why: the tone survives the average; pixel noise
#                                                                  does not.
#
#   2. Frequency (sine_fit, r2_curve, best_f0, alias).          1. Per core: R², the share of the series' variance a
#                                                                  sinusoid explains, on a fine grid of aliases
#                                                                  (finer than an FFT's 1/50 steps).
#                                                               2. f₀: the frequency whose aliases give the largest
#                                                                  R² summed over the cores fitted; the runner-up is
#                                                                  kept as a check.
#                                                               Why: one real frequency must fit every core at its
#                                                                  own alias; a chance peak fits only one.
#
#   3. Amplitude and coherence (sine_fit, coherence).           1. A: amplitude of the best sinusoid at the alias.
#                                                               2. κ: share of the tone power common to all pixels
#                                                                  and bands (1: one sinusoid; 0: each pixel its own
#                                                                  phase).
#                                                               3. band_cv, col_cv: spread (std ÷ mean) of the
#                                                                  common amplitude over bands and over columns.
#                                                               Why: the model uses one amplitude and phase for the
#                                                                  whole frame.
#
#   4. Rule and model (in the notebook).                        A tone if it explains most of the series and is
#                                                               common to the whole frame; A and the white rest are
#                                                               then averaged over the cores fitted.
#
# Returns: alias      a_n (cycles/line).
#          sine_fit   (R², A, φ).
#          r2_curve   R² at each grid frequency.
#          best_f0    [(f₀, summed R²), …], best first.
#          coherence  dict(kappa, band_cv, col_cv).
#          Fitted in Calibration Frames, Cell 3b; drawn by synth_core.tone_line.
# Refs: EMVA 1288 R4.0 Linear (2021) §4.3: row variations of line-scan cameras are temporal.
#       Gow et al. 2007, IEEE TED 54(6), Sec. VII-C: row noise has fixed and temporal parts.
#       Gilroy 2016, MSc thesis, Eq. 2.12: row noise tied to the line rate [grey literature].
# ----------------------------------------------------------------------------------------------------------------------

def alias(f0, fps):
    """Frequency the cube shows along the track (cycles/line, 0–0.5) for a tone at f0 Hz sampled once per line at
    fps lines/s: what is left of f0 / fps after whole cycles, folded into 0–0.5."""
    return np.abs(((np.asarray(f0) / fps + 0.5) % 1.0) - 0.5)


def sine_fit(s, a):
    """(R², A, φ) of the best-fitting sinusoid at frequency a (cycles/sample) in series s, by least squares:
    s ≈ c + A·sin(2π a t + φ), c a constant. R²: share of the variance of s it explains (0 none, 1 all)."""
    t = np.arange(len(s))
    X = np.stack([np.ones(len(s)), np.cos(2 * np.pi * a * t), np.sin(2 * np.pi * a * t)], 1)
    beta = np.linalg.lstsq(X, s, rcond=None)[0]
    r2 = 1 - ((s - X @ beta) ** 2).sum() / ((s - s.mean()) ** 2).sum()
    return float(r2), float(np.hypot(beta[1], beta[2])), float(np.arctan2(beta[1], beta[2]))


def r2_curve(s, grid):
    """R² of sine_fit at each frequency of grid (cycles/sample)."""
    return np.array([sine_fit(s, a)[0] for a in grid])


def best_f0(curves, fps, a_grid, f0_grid, top=2, apart=0.5):
    """The `top` frequencies f₀ (Hz) on f0_grid whose aliases explain most in all cores together, at least `apart` Hz
    from each other: [(f₀, sum of R²), …], best first. curves: {core: R² on a_grid (r2_curve)}; fps: {core: frame
    rate}."""
    score = sum(np.interp(alias(f0_grid, fps[n]), a_grid, c) for n, c in curves.items())
    out = []
    for i in np.argsort(score)[::-1]:
        if all(abs(f0_grid[i] - f) > apart for f, _ in out):
            out.append((float(f0_grid[i]), float(score[i])))
        if len(out) == top:
            break
    return out


def coherence(e, ok, a, far=np.arange(0.05, 0.5, 0.01), gap=0.05):
    """How much of the tone at frequency a (cycles/frame) is one sinusoid shared by all pixels and bands.
    e: frames (x, frame, band), each pixel's mean removed, NaN where invalid; ok: valid pixels (x, band).
    c: each pixel's tone as a complex number (amplitude and phase), c = Σ_t e·exp(−2πi a t).
    kappa: |mean c|² ÷ (mean |c|² − noise), the shared tone's power over all pixels' tone power. noise: mean |c|² at
           frequencies at least `gap` from a, removed so pixel noise is not counted as tone. NaN if the tone power is
           below 0.05 of the noise (no tone to judge).
    band_cv, col_cv: spread (std ÷ mean) of the shared amplitude over bands and over columns."""
    t = np.arange(e.shape[1])
    coef = lambda f: np.where(ok, np.nansum(e * np.exp(-2j * np.pi * f * t)[None, :, None], 1), np.nan)
    c = coef(a)
    noise = np.mean([np.nanmean(np.abs(coef(f)) ** 2) for f in far if abs(f - a) >= gap])
    power = np.nanmean(np.abs(c) ** 2) - noise
    kappa = float(np.abs(np.nanmean(c)) ** 2 / power) if power > 0.05 * noise else np.nan
    cv = lambda v: float(np.nanstd(v) / np.nanmean(v))
    return dict(kappa=kappa, band_cv=cv(np.abs(np.nanmean(c, 0))), col_cv=cv(np.abs(np.nanmean(c, 1))))

# ----------------------------------------------------------------------------------------------------------------------
# 2. White frames: how noisy each pixel is in presence of light?
#
# Data
#   1. x = 382 cross-track pixels; λ = 174 (VNIR), 274 (SWIR) bands.
#   2. The white panel is recorded for a fixed ≈ 0.67 s, so number of frames n_w grows with frame rate
#      (18 / 24 / 29 / 35).
#   3. y: (x, t, λ) in DN, the same layout as the dark frames.
#   4. s(x,λ) = μ_W − μ_D: a pixel's white signal, its white mean minus its dark mean.
#
# Model: each white reading y(x,λ,t) is the sum of four parts.
#   μ_W(x,λ)    white level      fixed per pixel, the same in all its frames; not noise, removed first.
#   L(t,λ)      line term        per row (one band, all pixels): ra + ep·s.
#                                ra: an offset shared by the whole row (as r + r_λ in the dark frames);
#                                ep: lamp flicker, which moves each pixel in proportion to its signal s.
#   G(x,t,λ)    column light     per spectrum (one pixel, all bands): s·(g0 + g1·u_λ).
#                                g0: the light on that pixel changes slightly from frame to frame, by about the
#                                same fraction in every band; g1: a tilt of that change across wavelength
#                                (u_λ = standardised wavelength).
#   n(x,λ,t)    pixel noise      dark noise + shot noise: what we want.
#
# Steps (aim: each pixel's own frame-to-frame noise, σ²_fast; everything else is removed first)
#
#   1. Keep usable pixels.                                       1. Bad pixels, and pixels at or near the ceiling
#                                                                   (above 95 %), are left out: a clipped reading
#                                                                   hides the noise.
#                                                                2. For SWIR, the level used here is the median,
#                                                                   which bit-8 errors do not move.
#
#   2. SWIR only: undo bit-8 errors.                             1. Some readings are exactly 256 DN off: one bit is
#                                                                   wrong.
#                                                                2. Each reading gets a chance of being wrong, from:
#                                                                   a. its bit 8: if set, the reading can only be too
#                                                                      high; if not, only too low. How often each
#                                                                      happens (p_up, p_dn) starts from the dark
#                                                                      frames and is then estimated;
#                                                                   b. which of the reading and the reading ± 256 is
#                                                                      closer to what the pixel should read in that
#                                                                      frame.
#                                                                3. 'Should read' = its level + L + G + the mean of
#                                                                   nearby frames (Gaussian, 2 frames wide, own frame
#                                                                   left out), so a slow change is not taken for an
#                                                                   error.
#                                                                4. Readings more than 5 σ from both values fit
#                                                                   neither and are left out, here and in σ²_fast.
#                                                                5. Later steps use both values, weighted by that
#                                                                   chance.
#
#   3. Subtract each pixel's white level μ_W.                    What is left: noise + slow changes.
#
#   4. Subtract two slow changes, L and G.                       1. L: a whole row (one band, all pixels) shifts
#                                                                   together in a frame (offset, lamp flicker).
#                                                                2. G: a whole spectrum (one pixel, all bands)
#                                                                   brightens or dims together in a frame; fitted
#                                                                   with each band weighted by 1 / its variance.
#                                                                3. Each is fitted and subtracted, twice in turn,
#                                                                   because each disturbs the other's fit.
#
#   5. Compare frames 1 and 2 apart.                             1. D(k) = variance of (frame t − frame t + k), per
#                                                                   pixel.
#                                                                2. Noise gives the same D for k = 1 and 2; a drift
#                                                                   still left adds more at k = 2 (assumed to grow
#                                                                   as k²).
#                                                                3. The variance is divided by n − k/n, not n,
#                                                                   because neighbouring differences share frames.
#
#   6. σ²_fast = (4·D(1) − D(2)) / 6 / keep                      1. This combination cancels a drift growing as k²:
#                                                                   the noise extrapolated to lag 0.
#                                                                2. keep: the fits of step 4 took a small share of
#                                                                   each pixel's noise; dividing by keep puts it back.
#
#   Check: d21 = D(2) / D(1) − 1                                 0: no drift left; > 0: drift left. In VNIR the
#                                                                slight alternation of frames alone gives ≈ −0.006.
#   Bias: frames are assumed independent, but VNIR               Raises σ²_fast by 4/3·|ρ₁|·σ²_pix, if only the
#   frames alternate slightly (Section 1).                       dark part alternates and frames 2 apart are
#                                                                independent: ≈ 0.8 % of σ²_fast. The same at every
#                                                                signal, so the gain offset c takes it up
#                                                                (Section 3).
#
# Returns: dict(s, s2f (x,λ), ok, ra, ep (t,λ), keep, res, off (x,t,λ; off = fitted L + G), nw, sbar (λ,), pu, pd,
#          d21). DN² (s in DN). Cached.
# Refs: Meola et al. 2011, Appl. Opt. 50(21), Eqs. 4, 8; EMVA 1288 R4.0 General §1.2 (assumption 3), §2.3 Eq. 18
#       (D(1)/2); EM: Dempster et al. 1977.
# ----------------------------------------------------------------------------------------------------------------------

FIT_MAX, SM_SIG = 0.95, 2.0                         # step 1: valid-pixel limit; step 2: width of local mean (frames)


def _line_fit(e, s, ok):
    """Step 4, L: per frame and band, least squares across pixels on [1, s] → ra (offset), ep (flicker), leverage h."""
    W = ok.astype(float); sm = np.where(ok, s, 0.0)
    n, Sx, Sxx = W.sum(0), (W * sm).sum(0), (W * sm * sm).sum(0)
    ez = np.where(ok[:, None, :], np.nan_to_num(e), 0.0)
    Se, Sxe = ez.sum(0), (sm[:, None, :] * ez).sum(0)
    ep = (n * Sxe - Sx * Se) / (n * Sxx - Sx ** 2); ra = (Se - ep * Sx) / n
    h = W * (1 / n + (sm - Sx / n) ** 2 / (Sxx - Sx ** 2 / n))
    return ra, ep, h


def _g_fit(e, s, ok, w_b, u):
    """Step 4, G: per pixel and frame, weighted least squares across bands on [s, s·u] → s·(g0 + g1·u), leverage h."""
    W = np.where(ok, w_b[None], 0.0); a0 = np.where(ok, s, 0.0); a1 = a0 * u[None]
    S00, S01, S11 = (W * a0 * a0).sum(1), (W * a0 * a1).sum(1), (W * a1 * a1).sum(1)
    ez = np.where(ok[:, None, :], np.nan_to_num(e), 0.0)
    b0, b1 = np.einsum("xb,xtb->xt", W * a0, ez), np.einsum("xb,xtb->xt", W * a1, ez)
    dt = np.where(S00 * S11 - S01 ** 2 > 0, S00 * S11 - S01 ** 2, np.nan)[:, None]
    g0, g1 = (S11[:, None] * b0 - S01[:, None] * b1) / dt, (S00[:, None] * b1 - S01[:, None] * b0) / dt
    G = np.nan_to_num(a0[:, None] * g0[:, :, None] + a1[:, None] * g1[:, :, None])
    h = W * (S11[:, None] * a0 ** 2 - 2 * S01[:, None] * a0 * a1 + S00[:, None] * a1 ** 2) / dt
    return G, np.nan_to_num(h)


def _fit_terms(e, s, ok, u, w_b, rounds=2):
    """Step 4: L and G fitted in turn; returns L + G, keep = (1 − h_L)(1 − h_G), ra, ep."""
    G = np.zeros_like(e)
    for _ in range(rounds):
        ra, ep, h_l = _line_fit(e - G, s, ok)
        L = np.nan_to_num(ra[None] + ep[None] * s[:, None, :])
        G, h_g = _g_fit(e - L, s, ok, w_b, u)
    return L + G, (1 - h_l) * (1 - h_g), ra, ep


def _em_bit8(y, ok, pu, pd, offset=None, n_iter=60, k_out=5.0, update_p=True):
    """Step 2 (SWIR): EM over 'y or y XOR 256' per reading, expected value μ + offset. Returns μ, σ², posterior mean
    reading, p_up, p_dn, readings used (outliers > k_out σ dropped after half the iterations)."""
    alt = y ^ 256; b1 = ((y >> 8) & 1).astype(bool)
    yf, af = y.astype(np.float64), alt.astype(np.float64)
    off = np.zeros_like(yf) if offset is None else offset
    med = np.median(yf - off, 1, keepdims=True)
    v0 = np.where(np.abs(af - off - med) < np.abs(yf - off - med), af, yf) - off
    mu, s2 = v0.mean(1, keepdims=True), np.maximum(v0.var(1, ddof=1, keepdims=True), 1.0)
    use = np.broadcast_to(ok[:, None, :], y.shape).copy()
    pu, pd = np.asarray(pu, float).copy(), np.asarray(pd, float).copy()
    for it in range(n_iter):
        m_ = mu + off
        z = (np.log(np.where(b1, 1 - pd, 1 - pu)) - (yf - m_) ** 2 / (2 * s2)) \
            - (np.log(np.where(b1, pu, pd)) - (af - m_) ** 2 / (2 * s2))
        wB = 1 / (1 + np.exp(np.clip(z, -60, 60)))                       # probability the reading is flipped
        if it == n_iter // 2:
            use &= np.minimum(np.abs(yf - m_), np.abs(af - m_)) / np.sqrt(s2) <= k_out
        wB = np.where(use, wB, 0.0); wA = 1 - wB
        u = use.astype(float); nT = np.maximum(u.sum(1, keepdims=True), 2)
        mu = (u * (wA * (yf - off) + wB * (af - off))).sum(1, keepdims=True) / nT
        m_ = mu + off
        s2 = np.maximum((u * (wA * (yf - m_) ** 2 + wB * (af - m_) ** 2)).sum(1, keepdims=True) / nT, 0.25)
        if update_p:
            sm_ = lambda a: np.nansum(np.where(use, a, 0.0), (0, 1))
            pu = np.clip(sm_(wB * b1) / sm_(np.where(b1, wB, wA)), 1e-4, 0.5)
            pd = np.clip(sm_(wB * ~b1) / sm_(np.where(b1, wA, wB)), 1e-4, 0.5)
    return mu[:, 0], (s2 * nT / (nT - 1))[:, 0], wA * yf + wB * af, pu, pd, use


def _loo_smoother(T):
    """Step 2 (SWIR): leave-one-out Gaussian weights over frames (a reading never enters its own local mean)."""
    d = np.arange(T)[:, None] - np.arange(T)[None]
    S = np.exp(-d ** 2 / (2 * SM_SIG ** 2)); np.fill_diagonal(S, 0.0)
    return S / S.sum(1, keepdims=True)


def _vario_moments(m1, m2, good, G=None, lags=(1, 2)):
    """Step 5 (SWIR): D(k) from per-reading posterior moments m1 = E[e], m2 = E[e²], with the fitted L + G removed."""
    D = []
    for k in lags:
        v = good[:, k:] & good[:, :-k]; n = np.maximum(v.sum(1), k + 2)
        Ed0 = m1[:, k:] - m1[:, :-k]; Gd = 0.0 if G is None else G[:, k:] - G[:, :-k]
        Ed = np.where(v, Ed0 - Gd, 0.0)
        Ed2 = np.where(v, m2[:, k:] + m2[:, :-k] - 2 * m1[:, k:] * m1[:, :-k] - 2 * Gd * Ed0 + Gd ** 2, 0.0)
        D.append((Ed2.sum(1) - Ed.sum(1) ** 2 / n) / (n - k / n))
    return np.stack(D)


@lru_cache(maxsize=None)
def white_noise(n, det):
    """White-frame pixel noise σ²_fast of core n, detector det (DN²), with slow changes removed."""
    sl, Dk = fx.ARRAYS[det], dark_noise(n, det)
    wlb = np.asarray(fx.wl[sl]); u = (wlb - wlb.mean()) / wlb.std()                        # u_λ
    y = np.asarray(fx.cores[n]["white"].data[fx.INT, :, sl], dtype=np.int64); T = y.shape[1]
    ok_d = ~np.asarray(fx.defect_mask(det))[fx.INT]                                        # not 'bad'
    clip = (y >= fx.CEIL[det]).any(1)                                                      # ever at the ceiling
    pu = pd = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                    # all-NaN bad pixels
        if det == "VNIR":
            yf = y.astype(np.float64); muW = yf.mean(1)
            # 1. Valid pixels
            ok = ok_d & ~clip & (muW <= FIT_MAX * fx.CEIL[det]); s = np.where(ok, muW - Dk["mu"], 0.0)
            # 3. Remove μ_W
            e = np.where(ok[:, None, :], yf - muW[:, None, :], np.nan)
            w_b = np.nan_to_num(1 / np.clip(np.nanmean(np.nanvar(e, 1), 0), 1e-6, None))  # band weights for G
            # 4. Fit and remove L and G
            off, keep, ra, ep = _fit_terms(e, s, ok, u, w_b)
            res = np.where(ok[:, None, :], e - off, np.nan)
            # 5. D(1), D(2)
            D = np.stack([np.nanvar(res[:, k:] - res[:, :-k], 1) * (T - k) / ((T - k) - k / (T - k)) for k in (1, 2)])
        else:
            nb = y.shape[2]
            # 1. Valid pixels (median: unaffected by flips)
            ok = ok_d & ~clip & (np.median(y, 1) <= FIT_MAX * fx.CEIL[det])
            # 2. Bit-8 flips: first with a constant pixel mean, then with L + G, then with a local mean of the residual
            mu, _, vh, pu, pd, _ = _em_bit8(y, ok, np.full(nb, 0.18), np.full(nb, 0.02))
            off = np.zeros(y.shape)
            for _ in range(2):
                muW = mu + off.mean(1)
                s = np.where(ok, muW - Dk["mu"], 0.0)
                e0 = np.where(ok[:, None, :], vh - muW[:, None, :], np.nan)
                w_b = np.nan_to_num(1 / np.clip(np.nanmean(np.nanvar(e0, 1), 0), 1e-6, None))
                off, _, _, _ = _fit_terms(e0, s, ok, u, w_b)
                mu, _, vh, pu, pd, _ = _em_bit8(y, ok, pu, pd, offset=off, update_p=False)
            S = _loo_smoother(T); slow = np.einsum("ts,xsb->xtb", S, np.nan_to_num(vh - mu[:, None] - off))
            for _ in range(3):
                mu, _, vh, pu, pd, use = _em_bit8(y, ok, pu, pd, offset=off + slow, update_p=False)
                slow = np.einsum("ts,xsb->xtb", S, np.nan_to_num(vh - mu[:, None] - off))
            # 3. Remove μ_W: posterior moments of e = y − μ_W
            yf, af = y.astype(np.float64), (y ^ 256).astype(np.float64)
            wB = (vh - yf) / (af - yf)                                                     # flip probability
            c0, c1 = yf - mu[:, None], af - mu[:, None]
            m1, m2 = (1 - wB) * c0 + wB * c1, (1 - wB) * c0 ** 2 + wB * c1 ** 2           # E[e], E[e²]
            # 4. Fit L and G on the posterior means
            off, keep, ra, ep = _fit_terms(np.where(ok[:, None, :], m1, np.nan), s, ok, u, w_b)
            # 5. D(1), D(2) from the posterior moments, L + G removed
            D = _vario_moments(m1, m2, use & ok[:, None, :], off)
            res = np.where(ok[:, None, :], m1 - off, np.nan)
        D = np.where(ok[None], D, np.nan) / keep[None]                                     # leverage corrected
        d21 = float(np.nanmean(D[1]) / np.nanmean(D[0]) - 1)                               # check (step 5)
    # 6. σ²_fast; mean white signal per band
    sbar = np.array([s[ok[:, b], b].mean() if ok[:, b].any() else np.nan for b in range(s.shape[1])])
    out = dict(s=s, s2f=(4 * D[0] - D[1]) / 6, ok=ok, ra=ra, ep=ep, keep=keep, res=res, off=off, nw=T, sbar=sbar,
               pu=float(np.median(pu)), pd=float(np.median(pd)), d21=d21)
    return _frozen(out)


# ----------------------------------------------------------------------------------------------------------------------
# 3. Gain: how much a pixel noise grows with its signal ('photon transfer').
#
# Why: the calibration frames give 'noise' at only two signals, dark (s = 0) and white. The Gain curve (shot noise
#      against signal) gives it at ANY signal, which drill-core readings require, since they span many signals (dark
#      minerals to bright grains). It helps later in synthetic noise modelling and subsequent denoising.
#
# Data
#  1. Per valid pixel (x, λ), from Sections 1–2: white signal (s) (DN), white noise (σ²_fast) and dark noise (σ²_pix)
#     (DN²).
#  2. One white exposure per run, at one light setting (no exposure series is recorded): the signal levels come from
#     different pixels and bands (the light varies along the slit and between bands), not from a series of
#     exposures as in EMVA (Linear §6.5: "at least 50 about equally spaced radiant exposures").
#
# Model: each pixel's shot noise is a straight line in its signal, v = c + K·s (EMVA Linear Eq. 50 has v = K·s; the
#        offset c is fitted as in §6.6, a line "with unknown offset and slope").
#
#   v(x,λ)      shot noise       σ²_fast − σ²_pix: the noise the light itself adds, as photons arrive at random (DN²).
#   s(x,λ)      white signal     μ_W − μ_D (DN): white mean (n_w = 18–35 frames) minus dark mean (50 frames).
#   K           system gain      the slope (DN per electron): shot noise grows in proportion to the signal.
#   c           offset           v at s = 0 (DN²); 0 in theory. Takes up any bias that is the same at every signal.
#                                VNIR: c = +0.05 … +0.07 DN², close to the ρ₁ bias of Section 2 (4/3·|ρ₁|·σ²_pix =
#                                0.04 … 0.06 DN²).
#
# One K, or one curve v(s) where the line is not straight (SWIR), per run and detector, pooled over pixels and bands.
# Precedents (details in Cell 11): Foi et al. 2007 (noise against mean, pixel by pixel over frames); Zhang et al.
# 2022 (gain of an HSI camera from one image); Meola et al. 2011, Eq. 27 (one gain for all rows and bands).
# Pooling assumes*:
#     i.   every 'band' follows the same curve: EMVA Linear §1.2, "Only the total quantum efficiency is wavelength
#          dependent" (assumption 5);
#     ii.  every 'pixel' follows it too: noise parameters "invariant with respect to time and space" (assumption 3);
#     iii. below the panel's lowest signal, v(s) cannot be measured: it is taken straight to 0 (lower bound), with a
#          line through the lowest bins as the upper bound (Section 8).
#
# Steps (aim: one shot-noise curve per run and detector, and its slope K)
#
#   1. Shot noise per pixel.                                     1. v = σ²_fast − σ²_pix, for valid pixels with
#                                                                   s > 0.
#
#   2. Average pixels of similar signal.                         1. Pixels are sorted by s and cut into NBINS = 40
#                                                                   bins of equal count: narrow where pixels are
#                                                                   many, wide where they are few.
#                                                                2. One pixel's v comes from only 18–35 frames and
#                                                                   is too noisy; a bin averages thousands of pixels
#                                                                   of nearly the same s, so each point (sb, vb) is
#                                                                   precise. Pooling pixels is valid only if they
#                                                                   share one curve (Model i–ii; Check).
#                                                                3. se: standard error of vb.
#
#   3. Fit a straight line, v = c + K·s.                         1. Weighted least squares (weights 1/se²) on the
#                                                                   bins up to K_RANGE = 70 % of (ceiling − dark
#                                                                   level).
#                                                                2. EMVA Linear §6.6 fits a line "with unknown
#                                                                   offset and slope" "over a saturation range from
#                                                                   0 to 70%"; here the ceiling stands in for
#                                                                   saturation.
#                                                                3. Near saturation the curve flattens, so the top
#                                                                   is left out.
#                                                                4. SWIR: v peaks and then falls well below the
#                                                                   ceiling: saturation by Release 3.1's definition,
#                                                                   "the maximum temporal variance", not by Release
#                                                                   4's overflow (Linear App. E.1, item 5). SWIR
#                                                                   uses the binned curve, so the 70 % line does not
#                                                                   enter its model.
#
#   4. Check that the line is straight.                          1. A quadratic is fitted to the same bins, and its
#                                                                   slope compared at the top and bottom of the
#                                                                   range: lin = slope_top / slope_bottom − 1
#                                                                   (lin_se from the fit's covariance).
#                                                                2. A straight line has lin = 0; a curve that
#                                                                   flattens has lin < 0. A simple form of EMVA's
#                                                                   local-slope check (Linear Eq. 51).
#                                                                3. lin per run:
#                                                                   VNIR: −6.4 … −10.5 %.
#                                                                   SWIR: −68.6 … −81.6 %.
#                                                                4. Which model is used is decided in Cell 5 by
#                                                                   miss, the largest error of K·s against the
#                                                                   curve (% of σ²):
#                                                                   VNIR: K = 0.00581 … 0.00586 DN/e⁻; miss ≤ 2.1 %.
#                                                                   SWIR: the binned curve (sb, vb), read between
#                                                                         neighbouring bins; miss 11.9 … 15.2 %.
#                                                                   K and c are still returned for SWIR, for
#                                                                   reference only.
#
#   Check: does one curve hold?                                  i.   Same curve in every band group?
#   (Model i–ii; one_curve)                                           ratio = Σ shot noise ÷ Σ curve at the same
#                                                                     signal, 8 groups of kept bands.
#                                                                     VNIR: yes, 0.989 … 1.017 in every group.
#                                                                     SWIR: 978–1171 nm 1.034 … 1.042 (SE 0.006),
#                                                                           above the curve in every run;
#                                                                           1375–1751 nm 0.979 … 0.992, below
#                                                                           in every run; others 0.993 … 1.005.
#                                                                ii.  Same curve in every column and pixel?
#                                                                     the part of each one's ratio shared by all
#                                                                     runs (covariance between runs), with its
#                                                                     detection limit:
#                                                                     VNIR: columns, none above 1.3 %;
#                                                                           pixels, none above 4.2 %.
#                                                                     SWIR: columns 2.5 %, at the limit (2.5 %);
#                                                                           pixels, none above 8.0 %.
#                                                                iii. Below the panel's signal: cannot be tested
#                                                                     with one exposure. VNIR: < 1 % of core
#                                                                     readings lie there; SWIR: ≈ half.
#
# Returns: gain: dict(sb, vb, se (bins), fit (bins used in step 3), K, K_se, c, c_se, lin, lin_se). Cached.
#          one_curve(det): dict(edges, group, group_se (runs × groups), col, col_lim, col_r, pix, pix_lim, pix_r).
#          Cached.
# Refs: EMVA 1288 R4.0 Linear (2021) §1.2, §6.5, §6.6, Eqs. 15, 50, 51, App. E.1; Meola et al. 2011, Appl. Opt.
#       50(21), Eqs. 8, 27; Foi et al. 2007, IEEE Sens. J. 7(10); Foi et al. 2008, IEEE TIP 17(10), §VII; Zhang, Fu
#       & Zhang 2022, IJCV, §4.2.1.
# ----------------------------------------------------------------------------------------------------------------------

NBINS, K_RANGE = 40, 0.70                           # step 2: number of bins; step 3: fraction of (ceiling − μ_D)


@lru_cache(maxsize=None)
def gain(n, det):
    """Photon transfer of core n, detector det: binned v(s), gain K (DN/e⁻), offset c (DN²), linearity."""
    w, Dk = white_noise(n, det), dark_noise(n, det)
    # 1. Shot noise per valid pixel: s = white signal (DN), v = shot noise (DN²)
    m = w["ok"] & np.isfinite(w["s2f"]) & (w["s"] > 0)
    s, v = w["s"][m], (w["s2f"] - Dk["s2"])[m]
    # 2. Equal-count bins of s: bin means and the SE of mean v
    o = np.argsort(s); S, V = np.array_split(s[o], NBINS), np.array_split(v[o], NBINS)
    sb, vb = np.array([a.mean() for a in S]), np.array([a.mean() for a in V])
    se = np.array([a.std(ddof=1) / np.sqrt(a.size) for a in V])
    # 3. K, c: straight line through the bins within the fit range
    fit = sb <= K_RANGE * (fx.CEIL[det] - np.nanmean(Dk["mu"]))
    (K, c), C1 = np.polyfit(sb[fit], vb[fit], 1, w=1 / se[fit], cov=True)
    # 4. Linearity: slope at the top vs the bottom of the range (quadratic fit v = q·s² + b·s + a)
    (q, b, _), C2 = np.polyfit(sb[fit], vb[fit], 2, w=1 / se[fit], cov=True)
    lo, hi = sb[fit].min(), sb[fit].max()
    k_bot, k_top = b + 2 * q * lo, b + 2 * q * hi
    lin = k_top / k_bot - 1
    g = np.array([2 * hi / k_bot - 2 * lo * k_top / k_bot ** 2,                     # ∂lin/∂q
                  1 / k_bot - k_top / k_bot ** 2, 0.0])                             # ∂lin/∂b, ∂lin/∂a
    out = dict(sb=sb, vb=vb, se=se, fit=fit, K=float(K), K_se=float(np.sqrt(C1[0, 0])), c=float(c),
               c_se=float(np.sqrt(C1[1, 1])), lin=float(lin), lin_se=float(np.sqrt(g @ C2 @ g)))
    return _frozen(out)


# Check (Model i–ii): one_curve, see the header's Check.
NGROUPS, C_MIN = 8, 0.25                            # band groups per detector; pixel check: lowest 25 % of c left out


def _curve_ratio(n, det):
    """Check: per valid pixel, shot noise v and the run's binned curve c(s) at its signal (NaN where not valid)."""
    w, Dk, g = white_noise(n, det), dark_noise(n, det), gain(n, det)
    m = w["ok"] & np.isfinite(w["s2f"]) & (w["s"] > 0)
    c = np.interp(w["s"], np.r_[0.0, g["sb"]], np.r_[0.0, g["vb"]])
    return np.where(m, w["s2f"] - Dk["s2"], np.nan), np.where(m, c, np.nan)


def _persistent(r):
    """Check: spread shared by all runs of per-unit ratios r (runs × units), from their covariance between runs (each
    run's sampling noise is independent, a unit's own offset is not). Per unit, q = mean of r_i·r_j over run pairs;
    spread = √mean q; detection limit = √(2·SE of mean q) (SE over units); mean correlation between runs."""
    r = r - np.nanmean(r, 1, keepdims=True)
    r = r[:, np.isfinite(r).all(0)]                                                 # units valid in every run
    i, j = np.triu_indices(len(r), 1)
    q = (r[i] * r[j]).mean(0)
    cor = np.mean([np.corrcoef(r[a], r[b])[0, 1] for a, b in zip(i, j)])
    return float(np.sqrt(max(q.mean(), 0.0))), float(np.sqrt(2 * q.std() / np.sqrt(q.size))), float(cor)


@lru_cache(maxsize=None)
def one_curve(det):
    """Check of Model i–ii, all runs of detector det, kept bands: does one curve hold for every band group, column and
    pixel? Ratio = shot noise ÷ the run's binned curve at the same signal (1 = on the curve)."""
    kb = np.isin(np.arange(np.asarray(fx.wl).size)[fx.ARRAYS[det]], np.asarray(fx.keep_bands()))
    wl = np.asarray(fx.wl)[fx.ARRAYS[det]][kb]
    grp = np.array_split(np.arange(kb.sum()), NGROUPS)
    G, Gse, col, pix = [], [], [], []
    for n in fx.CORE_NAMES:
        v, c = (a[:, kb] for a in _curve_ratio(n, det))
        ok = np.isfinite(v)
        vz, cz = np.where(ok, v, 0.0), np.where(ok, c, 0.0)
        # i. band groups: Σv / Σc over the group's pixels; SE of a ratio of sums
        R = np.array([vz[:, g].sum() / cz[:, g].sum() for g in grp])
        se = np.array([np.sqrt(np.sum(np.where(ok[:, g], v[:, g] - R[i] * c[:, g], 0.0) ** 2)) / cz[:, g].sum()
                       for i, g in enumerate(grp)])
        G.append(R); Gse.append(se)
        # ii. columns (Σ over bands) and single pixels (c above its lowest C_MIN quantile)
        col.append(vz.sum(1) / np.where(cz.sum(1) > 0, cz.sum(1), np.nan))
        pix.append(np.where(ok & (c >= np.nanquantile(c, C_MIN)), v / np.where(c > 0, c, np.nan), np.nan).ravel())
    col_s, col_l, col_r = _persistent(np.array(col))
    pix_s, pix_l, pix_r = _persistent(np.array(pix))
    out = dict(edges=np.array([[wl[g[0]], wl[g[-1]]] for g in grp]), group=np.array(G), group_se=np.array(Gse),
               col=col_s, col_lim=col_l, col_r=col_r, pix=pix_s, pix_lim=pix_l, pix_r=pix_r)
    return _frozen(out)

# ----------------------------------------------------------------------------------------------------------------------
# 4. References: the noise left in the dark and white references.
#
# Why: every reflectance reading is divided by its pixel's dark (D) and white (W) reference: R = (y − D)/(W − D).
#      Each reference is the average of a few frames, and every frame is noisy, so the average is slightly off from the
#      pixel's true level. That error is fixed: the same D and W divide every line of the scan, so it repeats in every
#      line and shows as along-track stripes. W averages more frames at higher frame rate, so its error shrinks: the
#      only noise term that changes with frame rate (Cell 9).
#
# Data: D = mean of 50 dark frames; W = mean (VNIR) or median (SWIR) of 18–35 white frames.
#
# Model: each reference keeps a fixed error per pixel and band.
#   δD          dark-reference error     a mean of n frames keeps 1/n of their noise variance (EMVA Linear §4.2).
#   δW          white-reference error    VNIR (mean): the same 1/n rule. SWIR (median of frames with bit-8 jumps): no
#                                        rule exists, so it is simulated.
#   Not included: slow light changes averaged into W; whether they are an error depends on the light during the scan.
#
# Steps (aim: the 'size' of each pixel's "reference error")
#
#   1. Predict, per pixel.                                       From the pixel's own frame noise (Sections 1–2):
#                                                                the 1/n rule, or the simulated median (SWIR W).
#                                                                D also × (1 + 2ρ₁): consecutive dark frames
#                                                                slightly alternate (Section 1).
#
#   2. Measure, per band.                                        References built from the odd and from the even
#                                                                frames; their difference holds only noise. This
#                                                                checks the prediction without its assumptions;
#                                                                per band, because one pixel's difference is too
#                                                                noisy. Compared like with like: D × (1 − 2ρ₁)
#                                                                (neighbouring frames fall in opposite halves);
#                                                                white ÷ keep (the L + G fits took part of each
#                                                                pixel's noise).
#
#   3. Combine.                                                  Prediction × (measured / predicted): each pixel's
#                                                                detail from step 1, the right level from step 2.
#
# Returns: dict(mD, mW measured; pD, pW per-pixel maps; rD, rW ratios; c; nw, T). DN². Cached.
# Refs: EMVA 1288 R4.0 Linear (2021) §4.2, Eq. 36; Meola et al. 2011, Appl. Opt. 50(21), §2.B.
# ----------------------------------------------------------------------------------------------------------------------

SEED = 20261125                                     # step 1: seed of the SWIR simulation (reproducible)


def _split_half(A, ok, agg):
    """Step 2: pixel-part variance (per band) of a reference built from all frames of A (x, t, λ), via odd/even."""
    a, b = A[:, 0::2], A[:, 1::2]
    d = np.where(ok, agg(a, 1) - agg(b, 1), np.nan)
    d = d - np.nanmean(d, 0)                                                        # band-common part removed
    return np.nanvar(d, 0, ddof=1) * (1 / A.shape[1]) / (1 / a.shape[1] + 1 / b.shape[1])


def _median_boot(muW, off, s2f, ok, pu, pd, R=4, seed=SEED):
    """Step 1 (SWIR): simulate the pipeline's median reference R times from each pixel's own level, slow changes (off),
    noise σ²_fast and the run's bit-8 flip rates. Returns per band: full-reference error variance (pixel part) and the
    odd/even split-half value (DN²)."""
    g = np.random.default_rng(seed); full = half = 0.0
    for _ in range(R):
        y = np.rint(muW[:, None] + off + np.sqrt(s2f)[:, None] * g.standard_normal(off.shape)).astype(np.int64)
        b1 = ((y >> 8) & 1).astype(bool)
        y = np.where(np.where(b1, g.random(y.shape) < pd, g.random(y.shape) < pu), y ^ 256, y) - off
        e = np.where(ok, np.median(y, 1) - muW, np.nan)
        full = full + np.nanvar(e - np.nanmean(e, 0), 0, ddof=1) / R
        half = half + _split_half(y, ok, np.median) / R
    return full, half


@lru_cache(maxsize=None)
def ref_noise(n, det):
    """Noise left in the dark and white references of core n, detector det (DN²): measured and per-pixel maps."""
    Dk, Wk = dark_noise(n, det), white_noise(n, det)
    ok, nw = Wk["ok"], Wk["nw"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        a = np.asarray(fx.dark(n, det)[fx.INT], np.float64)                         # bit-8 corrected dark frames
        y = np.asarray(fx.cores[n]["white"].data[fx.INT, :, fx.ARRAYS[det]], np.float64)   # raw white frames
        # 1. Predicted per pixel; SWIR W simulated (full reference and odd/even value)
        prD = np.where(ok, Dk["s2"] / a.shape[1], np.nan)                            # σ²_pix / 50 per pixel
        k = 2 * Dk["rho1"] * (1 - 1 / a.shape[1])                                   # D: 2ρ₁ (frame correlation)
        prW = np.where(ok, Wk["s2f"] / nw, np.nan)                                   # σ²_fast / n_w per pixel
        if det == "VNIR":
            fullW = halfW = np.nanmean(prW, 0)                                     # mean: σ²_fast / n_w
        else:
            muW = np.where(ok, Wk["s"] + Dk["mu"], 0.0); s2 = np.where(ok, Wk["s2f"], 0.0)
            fullW, halfW = _median_boot(muW, np.nan_to_num(Wk["off"]), s2, ok, Wk["pu"], Wk["pd"])
        # 2. Measured (odd/even; white: slow changes L + G removed first); ratio = measured / predicted
        y = np.where(ok[:, None, :], y - Wk["off"], np.nan)
        mD = _split_half(a, ok, np.mean)
        mW = _split_half(y, ok, np.mean if det == "VNIR" else np.median) / np.nanmean(np.where(ok, Wk["keep"],
                                                                                        np.nan), 0)  # leverage
        rD = np.nansum(mD) / np.nansum(np.nanmean(prD, 0) * (1 - k))                # odd/even keeps (1 − 2ρ₁)
        rW = np.nansum(mW) / np.nansum(halfW)
    # 3. Per-pixel maps
    c = fullW / np.nanmean(prW, 0)                                                  # median factor (1 for VNIR)
    pD = rD * (1 + k) * prD                                                         # full reference keeps (1 + 2ρ₁)
    out = dict(mD=mD, mW=mW, pD=pD, pW=rW * c * prW, rD=float(rD), rW=float(rW), c=c, nw=nw, T=a.shape[1])
    return _frozen(out)


# ----------------------------------------------------------------------------------------------------------------------
# 5. Band correlation: is a pixel's noise in one band correlated with its noise in the neighbouring bands?
#
# Why: spectral-regression estimators (classic residual, HySime, HYNPE) predict each band from the other bands and
#      take what is left as noise. This works because the signal is correlated between bands; noise correlated between
#      bands would be predicted as signal too and missed, so they assume uncorrelated noise (Acito et al. 2011). MR and
#      SSMR allow the noise of neighbouring bands to be correlated. The answer decides which of them the image-based
#      notebook can use. The scene cannot show it (its texture is shared between bands); the calibration frames have
#      no texture.
#
# Data: dark frames with μ, r and r_λ removed (Section 1, res) and white frames with μ_W, L and G removed (Section 2,
#       res); valid pixels only; each detector separately.
#
# Model: ρ_k = correlation of a pixel's noise between bands λ and λ + k, in the same frame; ρ_k = 0: independent.
#
# Steps (aim: ρ_k per band, for k = 1, 2, 3)
#
#   1. Keep only changes.                                        1. For each pixel and band: d = frame 1 − frame 2,
#                                                                   frame 3 − frame 4, … The pixel's fixed level
#                                                                   cancels; d holds what changed between the frames.
#                                                                2. No frame is used in two pairs, so the d's are
#                                                                   independent as long as the frames are (ρ₁ ≈ 0,
#                                                                   Section 1).
#
#   2. Remove the changes shared by many readings.               1. Part of each d is not the pixel's own noise but a
#                                                                   change shared by many readings: dark r (every
#                                                                   pixel and band) and r_λ (every pixel of a band);
#                                                                   white L (every pixel of a band) and G (every band
#                                                                   of a pixel). r and G, shared across bands, would
#                                                                   make the bands look correlated.
#                                                                2. They are removed before this section: the cleaned
#                                                                   frames of Sections 1–2 (res) are used here.
#                                                                3. Subtracting the mean of d over the pixels of each
#                                                                   band and pair is a safety step: it removes any
#                                                                   leftover on this section's pixel mask, which
#                                                                   differs slightly from Section 1's.
#
#   3. Put every pixel on the same scale.                        1. Some pixels are noisier than others; in the white
#                                                                   frames, brighter pixels are noisier. Left as they
#                                                                   are, the noisiest pixels would dominate step 4.
#                                                                2. Each pixel's d is therefore divided by the spread
#                                                                   its noise should have, √(2σ²). The factor 2 is
#                                                                   there because a difference of two frames carries
#                                                                   the noise of both.
#
#   4. Ask whether neighbouring bands move together.             1. For each pixel and frame pair, the scaled d in
#                                                                   band λ is multiplied by the one in band λ + k,
#                                                                   and the products are averaged over all pixels
#                                                                   and pairs. The result, ρ_k, is positive when the
#                                                                   two bands tend to rise and fall together, and
#                                                                   zero when they are independent.
#                                                                2. Neighbouring bands (k = 1) matter most; k = 2
#                                                                   and 3 show how far a correlation reaches, which
#                                                                   MR and SSMR need to know.
#                                                                3. Each band pair rests on many pixels and frame
#                                                                   pairs, so ρ_k is precise to about 1 % in the
#                                                                   dark frames and 1–2 % in the white frames.
#
#   Bias (white only): G removes each pixel's overall brightening in every frame, and it is fitted from all of that
#   pixel's bands. The fit also takes up a small part of the pixel's noise, the same part from every band, so
#   neighbouring bands end up looking slightly anti-correlated, by about −2/N_λ (−1.1 % in VNIR, −0.7 % in SWIR). The
#   dark frames have no G, so they carry no such bias.
#
# Returns: dict(dark=dict(rho, n), white=dict(rho, n)); rho, n: {k: (λ − k,)}. Cached.
# Refs: EMVA 1288 R4.0 General (2021) §2.3 Eq. 18 (frame pairs); Acito et al. 2011, IEEE TGRS 49(8); Mahmood, Robin &
#       Sears 2017, IEEE TGRS 55(3) (MR); Mahmood et al. 2018, IEEE JSTARS 11(10) (SSMR).
# ----------------------------------------------------------------------------------------------------------------------

LAGS = (1, 2, 3)                                    # step 4: band lags


def _lag_corr(y, ok, s2, lags=LAGS, axis=2):
    """Steps 1–4 on frames y (x, t, λ): correlation of pixel noise at lag k along bands (axis 2) or pixels (axis 0)."""
    T = y.shape[1] // 2 * 2
    d = np.where(ok[:, None, :], y[:, 0:T:2] - y[:, 1:T:2], np.nan)                 # 1. frame pairs
    d = d - np.nanmean(d, 0)                                                        # 2. shared changes removed
    z = d / np.sqrt(2 * np.where(ok, s2, np.nan))[:, None, :]                       # 3. unit variance per pixel
    rho, n = {}, {}
    for k in lags:                                                                  # 4. lag-k correlation
        a, b = (z[..., :-k], z[..., k:]) if axis == 2 else (z[:-k], z[k:])
        m = np.isfinite(a) & np.isfinite(b)
        a, b = np.where(m, a, 0.0), np.where(m, b, 0.0)
        rho[k] = (a * b).sum((0, 1)) / np.sqrt((a * a).sum((0, 1)) * (b * b).sum((0, 1)))     # per band (pair)
        n[k] = m.sum((0, 1))
    return dict(rho=rho, n=n)


@lru_cache(maxsize=None)
def band_corr(n, det):
    """Correlation of pixel noise between neighbouring bands (lags 1–3), dark and white frames, core n, detector det."""
    Dk, Wk = dark_noise(n, det), white_noise(n, det)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = dict(dark=_lag_corr(Dk["res"], Wk["ok"], Dk["s2"]), white=_lag_corr(Wk["res"], Wk["ok"], Wk["s2f"]))
    return _frozen(out)


# ----------------------------------------------------------------------------------------------------------------------
# 6. Pixel correlation: is a pixel's noise correlated with the noise of its neighbours across the track?
#
# Why: image-based estimators that work on neighbouring pixels (differences of adjacent pixels, patches, local windows)
#      separate noise from scene by assuming the noise of neighbouring pixels is independent. Noise shared between
#      neighbours partly cancels in their difference, Var(d) = 2σ²(1 − ρ), so these estimators would read low. The scene
#      cannot show it (its texture is shared between neighbours); the calibration frames have no texture.
#
# Data: dark frames with μ, r and r_λ removed (Section 1, res) and white frames with μ_W, L and G removed (Section 2,
#       res); valid pixels only; each detector separately.
#
# Model: ρ_k = correlation between 'noise of pixel x' and 'noise of pixel x + k' (k pixels further across the
#        track), in the same band and frame; ρ_k = 0: independent.
#
# Steps (aim: ρ_k per band, for k = 1 … 128 pixels; steps 1–3 as in Section 5)
#
#   1. Keep only changes.                                        1. For each pixel and band: d = frame 1 − frame 2,
#                                                                   frame 3 − frame 4, … The pixel's fixed level
#                                                                   cancels; d holds what changed between the frames.
#
#   2. Remove the changes shared by many readings.               1. The offsets shared by a whole row of pixels (r,
#                                                                   r_λ, L) are removed before this section; they
#                                                                   would make all pixels look correlated.
#                                                                2. Subtracting the mean of d over the pixels of
#                                                                   each band and pair is the same safety step as
#                                                                   in Section 5.
#
#   3. Put every pixel on the same scale.                        1. Each pixel's d is divided by √(2σ²), so the
#                                                                   noisiest pixels do not dominate step 4.
#
#   4. Ask whether nearby pixels move together.                  1. Lag k = how many pixels apart, two pixels are
#                                                                   across the track (k = 1: next-door neighbours).
#                                                                2. For each band and frame pair: take the scaled d
#                                                                   of pixel x and the scaled d of pixel x + k, and
#                                                                   multiply the two. Do this for every x; the
#                                                                   average of these products, over all pixels and
#                                                                   pairs, is ρ_k.
#                                                                3. Reading ρ_k: above 0, the two pixels' noise
#                                                                   rises and falls together; 0, independent; below
#                                                                   0, opposite.
#                                                                4. Lags 1–8 show how far a local spread reaches;
#                                                                   12–128, roughly doubling, shows patterns that
#                                                                   repeat across the slit, as readout channels
#                                                                   would give. 128 is about a third of the 382
#                                                                   pixels, so every lag still has many pixel pairs.
#
#   Bias: each row of pixels (one band, one frame) has its shared offset removed before the correlation: in the dark
#   frames its mean over the N_x pixels (Section 1 and step 2), in the white frames the L fit (Section 2). What is
#   removed is partly the pixels' own noise, taken from all of them alike, so they end up slightly anti-correlated:
#   about −1/(N_x − 1) ≈ −0.3 % in the dark frames, and −2/N_x ≈ −0.5 % in the white, where the L fit removes two
#   numbers (offset and flicker) instead of one. The bias is the same at every lag, so it shifts all ρ_k equally and
#   creates no pattern.
#
# Returns: dict(dark=dict(rho, n), white=dict(rho, n)); rho, n: {k: (λ,)}. Cached.
# Refs: as Section 5; Bioucas-Dias & Nascimento 2008, IEEE TGRS 46(8), §III-A (shift difference); Liu et al. 2013,
#       IEEE TIP 22(12) (patches).
# ----------------------------------------------------------------------------------------------------------------------

LAGS_X = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)    # step 4: pixel lags


@lru_cache(maxsize=None)
def pixel_corr(n, det):
    """Correlation of pixel noise between pixels k apart across the track (LAGS_X), dark and white frames."""
    Dk, Wk = dark_noise(n, det), white_noise(n, det)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = dict(dark=_lag_corr(Dk["res"], Wk["ok"], Dk["s2"], LAGS_X, axis=0),
                   white=_lag_corr(Wk["res"], Wk["ok"], Wk["s2f"], LAGS_X, axis=0))
    return _frozen(out)


# ----------------------------------------------------------------------------------------------------------------------
# 7. Scene cubes: the input of every later step, per run and detector.
#
# Data: the pre-processing pipeline's cropped, trimmed, filled reflectance cubes (fenix_core.filled) and their
#       references D, W (fenix_core.ref):
#     - cropped to the tray interior (CROP_X, CROP_L: 250 × 480; rock and wood);
#     - noisy bands trimmed (SNR < 10), VNIR only: 412 kept (VNIR 138 of 174, SWIR all 274);
#     - bad pixels replaced from their spectral-spatial neighbours (MSS-BPR, Fischer et al. 2007).
#
# Steps
#
#   1. R = filled reflectance, bands of one detector.            1. The cube downstream tasks use.
#
#   2. DN = R · (W − D), per pixel and band.                     1. Each reading's signal in dark-subtracted counts
#                                                                   (used by Section 8).
#
#   3. fill, keep: filled readings, kept bands.                  1. From the pipeline (fill mask, band trimming).
#
#   4. sat = readings with raw DN + D above SAT[det].            1. VNIR: FIT_MAX × ceiling (Section 2); SWIR:
#                                                                   55 kDN, where shot noise peaks (Section 3).
#
# Returns: scene_cube: dict(R, DN (x, line, λ; float32), D, sW (x, λ; W − D), fill (x, λ), keep (λ,), sat (x, line, λ)).
#          Cached.
#          to_crop: calibration arrays (INT columns) cut to the crop's columns.
# Refs: Fischer, Downes & Leathers 2007, Proc. SPIE 6565, 65651E, §3.4 (MSS-BPR); pre-processing pipeline (crop,
#       fill, band trimming).
# ----------------------------------------------------------------------------------------------------------------------


SAT = {"VNIR": FIT_MAX * fx.CEIL["VNIR"], "SWIR": 55_000}   # step 5: raw DN above which readings are excluded


@lru_cache(maxsize=None)
def scene_cube(n, det):
    """Filled reflectance R and dark-subtracted DN on the crop, detector det; fill mask and kept bands."""
    sl = fx.ARRAYS[det]
    R = np.asarray(fx.filled(n)[:, :, sl], np.float32)                                    # 1. (x, line, λ)
    D, W = (np.asarray(fx.ref(n, k, det), np.float64)[fx.CROP_X] for k in ("dark", "white"))
    sW = W - D
    DN = (R * sW[:, None, :]).astype(np.float32)                                          # 2. y − D
    fill = np.asarray(fx.fill_mask(), bool)[:, sl]                                         # 3.
    keep = np.isin(np.arange(np.asarray(fx.wl).size)[sl], np.asarray(fx.keep_bands()))    # 4.
    sat = DN + D[:, None, :] > SAT[det]                                                    # 5.
    return _frozen(dict(R=R, DN=DN, D=D, sW=sW, fill=fill, keep=keep, sat=sat))


def to_crop(a):
    """Calibration arrays (over INT columns, first axis) → the crop's columns (CROP_X)."""
    assert fx.INT.start <= fx.CROP_X.start and fx.CROP_X.stop <= fx.INT.stop, "crop outside INT"
    return np.asarray(a)[fx.CROP_X.start - fx.INT.start:fx.CROP_X.stop - fx.INT.start]


# ----------------------------------------------------------------------------------------------------------------------
# 8. Noise prediction from the calibration frames: the predicted noise of each scene reading, by part.
#
# Why: the reference the image-based estimates are compared with (Section 9).
#      The frames hold no scene. They give each noise part per pixel and band, with shot noise as a function of signal,
#      so each reading's noise is predicted at its own signal. Not included: noise the scene itself adds (e.g.
#      impulsive readings).
#
# Data: the calibration export (noise_calib/), per run; the scene cube (Section 7).
#
# Model: a reading's noise variance is the sum of five parts, each measured on the frames:
#   pix     pixel noise              the pixel's own noise with no light (Section 1).
#   shot    shot noise               grows with the reading's signal (Section 3).
#   line    row offsets              shared by a whole row of pixels (Section 1).
#   dD      dark-reference error     fixed per pixel and band (Section 4).
#   dW      white-reference error    fixed per pixel and band; shrinks as n_w grows with frame rate (Section 4).
#   In reflectance R = (y − D)/(W − D), every part is divided by (W − D)², and the reference errors are weighted by
#   how much R depends on them: dD by (1 − R)², dW by R².
#
# Steps (aim: each reading's predicted variance, by part)
#
#   1. Pool each part over the four runs, except dW.             1. Pooled = averaged; the runs are treated as
#                                                                   repeats of one measurement.
#                                                                2. dW is the only part that follows frame rate
#                                                                   (calibration notebook Cell 9), so it stays per run.
#
#   2. Shot noise at each reading's signal.                      1. VNIR: one gain K (Section 3).
#                                                                2. SWIR: the binned curve, read between bins; no
#                                                                   single K (Section 3).
#                                                                3. SWIR below the lowest bin (≈ half its readings):
#                                                                   not measured, so bracketed: a line from the lowest
#                                                                   bin to 0 (low="interp", used) or the line through
#                                                                   the lowest bins, extended (low="line", upper bound).
#
#   3. Add the parts; for R, weight and divide (Model).          1. Independent sources add as variances.
#
#   4. valid: readings a noise statistic may use.                1. Valid in the frames (ok, step 1); kept band, not
#                                                                   filled, not saturated (Section 7).
#
# Returns: pooled_terms: dict(s2_pix, pD, ok, sb, vb, K, line, r; r = the part of line shared by all bands).
#          predict: dict(pix, shot, line, dD, dW) per reading, in DN² or R², and valid.
#          low_line: the line of step 2.3 (a, b and their standard errors).
# Refs: EMVA 1288 R4.0 General (2021) Eq. 57 (dark noise), §4.3 (row offsets); Linear (2021) Eq. 50 (shot noise),
#       §4.2 (reference errors); calibration-frames notebook (Cells 3–6, 9).
# ----------------------------------------------------------------------------------------------------------------------


def pooled_terms(cals):
    """Run-pooled frame terms on the crop from the export of all runs of one detector (list of npz dicts)."""
    st = lambda k: np.stack([to_crop(c[k]) for c in cals])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                                 # all-NaN bad pixels
        s2_pix, pD = np.nanmean(st("s2_pix"), 0), np.nanmean(st("pD"), 0)
    return dict(s2_pix=s2_pix, pD=pD, ok=st("ok").all(0),
                sb=np.mean([c["sb"] for c in cals], 0), vb=np.mean([c["vb"] for c in cals], 0),
                K=float(np.mean([c["K"] for c in cals])),
                line=float(np.mean([c["s2_r"] + c["s2_rl"] for c in cals])),
                r=float(np.mean([c["s2_r"] for c in cals])))                    # part of line shared by all bands


def predict(det, pool, pW, s, unit="R", lines=slice(None), low="interp"):
    """Predicted noise variance of each scene reading by term (pix, shot, line, dD, dW), unit "DN" (DN²) or "R";
    low = "interp" (lower) or "line" (upper bound) for SWIR readings below the lowest bin."""
    DN = np.asarray(s["DN"][:, lines], np.float64)
    if det == "VNIR":
        shot = pool["K"] * np.clip(DN, 0, None)
    else:
        shot = np.interp(DN, np.r_[0.0, pool["sb"]], np.r_[0.0, pool["vb"]])
        if low == "line":
            f = low_line(pool["sb"], pool["vb"])
            shot = np.where(DN < pool["sb"][0], np.clip(f["a"] + f["b"] * DN, 0, None), shot)
    one = np.ones_like(DN)
    t = dict(pix=pool["s2_pix"][:, None, :] * one, shot=shot, line=pool["line"] * one, dD=pool["pD"][:, None, :] * one,
             dW=np.zeros_like(DN))
    if unit == "R":
        sW = np.where(s["sW"] > 0, s["sW"], np.nan)                                    # W − D ≤ 0: dead elements
        R, g = np.asarray(s["R"][:, lines], np.float64), 1 / sW[:, None, :] ** 2
        t = dict(pix=t["pix"] * g, shot=t["shot"] * g, line=t["line"] * g, dD=(1 - R) ** 2 * t["dD"] * g,
                 dW=R ** 2 * to_crop(pW)[:, None, :] * g)
    valid = (pool["ok"] & s["keep"][None] & ~s["fill"])[:, None, :] & ~s["sat"][:, lines]
    return t, valid


def low_line(sb, vb, nlow=10):
    """Upper bound for predict(low="line"): line v = a + b·s through the lowest nlow bins (OLS); a, a_se, b, b_se."""
    X = np.c_[np.ones(nlow), sb[:nlow]]
    coef, res, *_ = np.linalg.lstsq(X, vb[:nlow], rcond=None)
    s2 = float(res[0]) / (nlow - 2) if res.size else 0.0
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    return dict(a=float(coef[0]), a_se=float(se[0]), b=float(coef[1]), b_se=float(se[1]))



# ----------------------------------------------------------------------------------------------------------------------
# 9. Image-based noise estimators: each scene cube's noise, estimated from the cube alone (9a; image notebook Cell 5i),
#    and compared like with like with the Section 8 prediction (9b; Cell 5ii); 9c prints their tables.
#
# Why: the prediction (Section 8) comes from the frames alone, so it cannot show noise that only the scene adds.
#      Estimating the noise from the scene itself, and comparing the two, shows how much of it the frames explain.
#      Only spectral regression is used: the scene is textured and has almost no homogeneous areas, which rules out
#      methods that compare neighbouring pixels, while its noise is uncorrelated between bands (calibration notebook
#      Cell 7), which is what spectral regression needs. Why these four: image notebook Cell 5i.
#
# Data: a scene cube (Section 7) in R, as a matrix of kept pixels × kept bands.
#
# Estimators:
#   CR      classic residual        the baseline: each band regressed on all others, the residual taken as noise.
#   MR      modified residual       CR without its bias; the only one of the four that also estimates the noise
#                                   correlation between bands.
#   HYNPE   signal-dependent fit    splits the noise into a part that grows with signal and a part that does not;
#                                   assumes noise uncorrelated between bands.
#   MS21    signal-dependent MR     HYNPE's split (signal-dependent and -independent parts) without that assumption,
#                                   built on MR.
#
# Steps (aim: each band's noise variance, in total and split into the parts with and without signal)
#
#   1. X, M: the kept pixels × kept bands, in R, with a          1. Why R, not DN: in DN each band carries its own
#      statistic mask.                                              across-track gain pattern, which no other band can
#                                                                   predict, so the regression reads it as noise (SWIR:
#                                                                   MR 2.2× the prediction in DN, 1.5× in R).
#                                                                2. Why the mask: filled, saturated and invalid readings
#                                                                   are not measurements, so they stay out of every
#                                                                   statistic. Filled readings still serve as
#                                                                   predictors, as the regression needs whole spectra
#                                                                   (Section 7).
#
#   2. CR and MR: each band regressed on all other bands.        1. Why regression on the other bands: the signal is
#                                                                   strongly correlated between bands, so they predict
#                                                                   it and leave mostly noise; this correlation is "the
#                                                                   main reason underlying the good performance"
#                                                                   (HySime, Sec. III-A).
#                                                                2. Why MR: CR's residual also carries the other bands'
#                                                                   noise, brought in by the regression, so CR reads too
#                                                                   high even for uncorrelated noise. MR solves for that
#                                                                   part (Mahmood et al. 2017, Eqs. 19–22).
#                                                                3. CR uncentred, MR centred: as in each paper.
#                                                                4. Why MR_DIAG = 2: the frames show no noise
#                                                                   correlation between bands to estimate, and each
#                                                                   extra diagonal takes up scene structure instead.
#                                                                   SWIR MR ÷ prediction reads 1.5, 1.6 and 1.7 with 2,
#                                                                   5 and 8 diagonals, but stays at the truth on
#                                                                   synthetic noise; with 20, MR reads ρ₁ ≈ 0.08 on
#                                                                   white noise added to the real cube, where the truth
#                                                                   is 0.
#
#   3. HYNPE: σ² = a·ŝ + b per band, fitted to CR's residual     1. Why: shot noise makes the variance grow with signal;
#      and prediction ŝ by maximum likelihood.                      HYNPE separates that part (Acito et al. 2011, Eqs.
#                                                                   2, 4, 6).
#                                                                2. Why fit log a and log b: variances must stay
#                                                                   positive (ours; L-BFGS-B). The search starts from
#                                                                   the method of moments (Eq. 6), or, where that gives
#                                                                   a or b ≤ 0, from half the residual variance in each
#                                                                   term (ours).
#
#   4. MS21: MR on the darker and the brighter half of the       1. Why: the same split as HYNPE, but built on MR, so it
#      pixels (split at the median spectral norm); the two          allows noise correlated between bands (Mahmood &
#      results give a and b.                                        Sears 2021, Eqs. 12–15).
#                                                                2. Why absolute values: a negative variance has no
#                                                                   meaning; the paper takes absolute values, and the
#                                                                   negatives are counted (ms_neg).
#
#   Numerics (ours; the same results in exact arithmetic, but faster and better conditioned): the columns are scaled
#   to unit RMS, and all p regressions come from one inverse P = (ZᵀZ)⁻¹, since the residual of band i is (Z·P)_i / P_ii
#   and its coefficients are −P_ki / P_ii (the identity behind HySime Eqs. 11–14).
#
# Returns: scene_matrix: X (N, p), M (N, p) and the kept pixels px (x, line).
#          estimate: dict(cr, mr, mr_cov); with sd=True also hy_sd, hy_si, hy_ok, hy_s, hy_mean and the ms21 keys.
#          ms21: dict(ms_n, ms_t, ms_s, ms_mean, ms_neg) (step 4 alone, e.g. on parts of a scan). Variances per band,
#          in the unit of X.
#          predicted_band_mean: the Section 8 prediction by term, averaged per band over exactly the readings the
#          estimators use, so the two are compared like with like.
#          seen_prediction: that prediction minus r, the part a spectral regression cannot see (and minus shot noise).
#          dw_injection: a δW-like pattern to add to R, to measure how much of a reference error the estimators see
#          (a check run once; Cell 5ii's Q3 quotes its result).
#          text_table: the plain-text table of Cells 5i and 5ii (question blocks divided by │, centred).
# Refs: Bioucas-Dias & Nascimento 2008, IEEE TGRS 46(8); Mahmood, Robin & Sears 2017, IEEE TGRS 55(3); Acito, Diani &
#       Corsini 2011, IEEE TGRS 49(8); Mahmood & Sears 2021, Remote Sens. Lett. 12(10).
# ----------------------------------------------------------------------------------------------------------------------

# 9a. Estimators (image notebook Cell 5i).

MR_DIAG = 2                                           # MR: diagonals of Δ estimated (variance, lag-1 covariance)


def scene_matrix(s, unit, ok):
    """Pixels × kept bands of a scene cube (Section 7) for the estimators: X (N, p), statistic mask M (N, p), and the
    kept pixels px (x, line). Pixels with a saturated kept-band reading are dropped (regression needs whole spectra)."""
    k = np.asarray(s["keep"])
    X = np.asarray(s[unit][:, :, k], np.float64)
    px = ~s["sat"][:, :, k].any(2) & np.isfinite(X).all(2)
    M = np.broadcast_to((np.asarray(ok)[:, k] & ~s["fill"][:, k])[:, None, :], X.shape)
    return X[px], M[px], px


def _regress(X, centre):
    """Each band on all other bands, least squares: residuals E (N, p), coefficients G (p, p; G[i, k] = α_k of band i,
    G[i, i] = 0), and the band means removed (zeros if not centred)."""
    mu = X.mean(0) if centre else np.zeros(X.shape[1])
    sc = np.sqrt(((X - mu) ** 2).mean(0))
    Z = (X - mu) / sc
    P = np.linalg.inv(Z.T @ Z)
    d = np.diag(P)
    E = (Z @ P) / d * sc
    G = -P / d[:, None] * sc[:, None] / sc[None, :]                                  # P symmetric: P_ki = P_ik
    np.fill_diagonal(G, 0.0)
    return E, G, mu


def _masked_mean(a, m, axis=0):
    return (a * m).sum(axis) / m.sum(axis)


def _mr(E, G, M, ndiag=MR_DIAG):
    """MR (Mahmood et al. 2017, Eqs. 19–22): the first ndiag diagonals of the noise covariance Δ from centred CR
    residuals E and coefficients G; R_ij over readings valid in both bands."""
    p = E.shape[1]
    K = np.concatenate([np.arange(p - d) for d in range(ndiag)])
    L = np.concatenate([np.arange(d, p) for d in range(ndiag)])
    r = np.concatenate([_masked_mean(E[:, :p - d] * E[:, d:], M[:, :p - d] & M[:, d:]) for d in range(ndiag)])
    I, J, off = K[:, None], L[:, None], (K != L)[None, :]                         # equations (I, J) × unknowns (K, L)
    A = ((I == K) & (J == L)).astype(float)
    A += G[np.ix_(K, K)] * G[np.ix_(L, L)] + off * G[np.ix_(K, L)] * G[np.ix_(L, K)]        # ᾱ(i)ᵀΔᾱ(j)
    A -= G[np.ix_(K, K)] * (J == L) + off * G[np.ix_(K, L)] * (J == K)                     # ᾱ(i)ᵀΔ_j
    A -= G[np.ix_(L, K)] * (I == L) + off * G[np.ix_(L, L)] * (I == K)                     # ᾱ(j)ᵀΔ_i
    delta = np.linalg.solve(A, r)
    var = delta[:p]
    cov, i0 = {}, p
    for d in range(1, ndiag):
        cov[d], i0 = delta[i0:i0 + p - d], i0 + p - d
    return dict(var=var, cov=cov, cr=r[:p])


def _hynpe_band(n, s):
    """HYNPE step 2 (Acito et al. 2011, Eqs. 4, 6) for one band: ML (γ_SD, γ_SI) of σ² = γ_SD·s + γ_SI from residuals
    n and signal s (clipped at 0); the method of moments starts the search."""
    s = np.clip(s, 0.0, None)
    P1, P2, sb, Ps = np.mean(n ** 2), np.mean(n ** 4) / 3, s.mean(), np.mean(s ** 2)
    a0 = np.sqrt(max(P2 - P1 ** 2, 0.0) / (Ps - sb ** 2))                          # Eq. 6
    b0 = P1 - a0 * sb
    if not (a0 > 0 and b0 > 0):                                                     # MoM outside the constraints
        a0, b0 = 0.5 * P1 / max(sb, 1e-12), 0.5 * P1
    n2 = n ** 2

    def nll(u):                                                                     # −ln Λ / M (Eq. 4), u = ln γ
        a, b = np.exp(u)
        v = a * s + b
        q = 1 / v - n2 / v ** 2
        return 0.5 * np.mean(np.log(v) + n2 / v), 0.5 * np.array([a * np.mean(s * q), b * np.mean(q)])

    res = minimize(nll, np.log([a0, b0]), jac=True, method="L-BFGS-B")
    a, b = np.exp(res.x)
    return a, b, bool(res.success)


def estimate(X, M, sd=False, ndiag=MR_DIAG):
    """CR, MR and (sd=True) HYNPE and MS21 on X (N, p) with statistic mask M; see the section header."""
    Mf = M.astype(float)
    E0, _, _ = _regress(X, centre=False)                                            # HySime: uncentred
    out = dict(cr=_masked_mean(E0 ** 2, Mf))
    E1, G1, _ = _regress(X, centre=True)                                            # MR: centred
    m = _mr(E1, G1, M, ndiag)
    out.update(mr=m["var"], mr_cov=m["cov"])
    if sd:
        S = X - E0                                                                  # ŝ = prediction (Eq. 9)
        g = [_hynpe_band(E0[M[:, i], i], S[M[:, i], i]) for i in range(X.shape[1])]
        out.update(hy_sd=np.array([v[0] for v in g]), hy_si=np.array([v[1] for v in g]),
                   hy_ok=np.array([v[2] for v in g]))
        out["hy_s"] = _masked_mean(np.clip(S, 0, None), Mf)
        out["hy_mean"] = out["hy_sd"] * out["hy_s"] + out["hy_si"]
        out.update(ms21(X, M, ndiag))
    return out


def ms21(X, M, ndiag=MR_DIAG):
    """MS21 (Mahmood & Sears 2021, Eqs. 12–15): MR on the darker and the brighter half of the pixels (split at the
    median spectral norm) → a (ms_t) and b (ms_n) per band, as absolute values; ms_neg counts the raw negatives;
    ms_s = band mean; ms_mean = b + a·ms_s."""
    Mf = M.astype(float)
    nrm = np.linalg.norm(X, axis=1)
    dl, sbar = [], []
    for h in (nrm <= np.median(nrm), nrm > np.median(nrm)):                         # A dark, B bright
        E, G, _ = _regress(X[h], centre=True)
        dl.append(_mr(E, G, M[h], ndiag)["var"])
        sbar.append(_masked_mean(X[h], Mf[h]))
    (DA, DB), (sA, sB) = dl, sbar
    Dn, Dt = (sB * DA - sA * DB) / (sB - sA), (DB - DA) / (sB - sA)
    out = dict(ms_n=np.abs(Dn), ms_t=np.abs(Dt), ms_neg=int((Dn < 0).sum() + (Dt < 0).sum()),
               ms_s=_masked_mean(X, Mf))
    out["ms_mean"] = out["ms_n"] + out["ms_t"] * out["ms_s"]
    return out


# 9b. Comparison with the prediction (image notebook Cell 5ii).


def predicted_band_mean(det, pool, pW, s, unit, px, chunk=64):
    """Noise prediction from the calibration frames (Section 8), by term, averaged per kept band over the readings the
    estimators use (valid readings of the kept pixels px); chunked over lines."""
    k = np.asarray(s["keep"])
    tot, cnt = {}, 0
    for a in range(0, px.shape[1], chunk):
        t, valid = predict(det, pool, pW, s, unit, lines=slice(a, a + chunk))
        m = (valid & px[:, a:a + chunk, None])[:, :, k]
        cnt = cnt + m.sum((0, 1))
        for key, v in t.items():
            tot[key] = tot.get(key, 0) + np.where(m, v[:, :, k], 0.0).sum((0, 1))
    return {key: v / cnt for key, v in tot.items()}


def seen_prediction(pred, pool):
    """The prediction a spectral regression can see: total − r (r = the row-offset part shared by all bands, which the
    other bands predict as signal), and that minus shot noise (the signal-independent rest); per band."""
    seen = sum(pred.values()) - pred["line"] * pool["r"] / pool["line"]
    return seen, seen - pred["shot"]


def dw_injection(X, px, s, pW, m, rng):
    """δW-like pattern added to R (the check quoted in Cell 5ii, Q3): per pixel and band a fixed error e ~ N(0, m·σ²_δW)
    (calibration export pW), the same in every line; enters R as δR = −R·e / s_W (Section 8). Returns δR for the rows
    of X."""
    k = np.asarray(s["keep"])
    sW = np.asarray(s["sW"])[:, k]
    v = np.nan_to_num(np.asarray(to_crop(pW), np.float64)[:, k])                   # NaN (bad pixel): no injection
    f = np.where(sW > 0, rng.normal(size=v.shape) * np.sqrt(m * v) / np.where(sW > 0, sW, 1.0), 0.0)
    return -X * f[np.nonzero(px)[0]]                                                 # row → its pixel x.


# 9c. Display (image notebook Cells 5i and 5ii).


def text_table(index, groups, gap="  "):
    """Plain-text table for the notebook: the index, then one block of columns per question, divided by unbroken │;
    headers and values centred. groups: [(title, {column: list of strings})]."""
    rows = [[""], [""]] + [[i] for i in index]
    for title, cols in groups:
        w = [max(len(h), *map(len, v)) for h, v in cols.items()]
        short = max(len(title) - (sum(w) + len(gap) * (len(w) - 1)), 0)                # widen columns to fit the title
        w = [k + short // len(w) + (j < short % len(w)) for j, k in enumerate(w)]
        body = [list(cols)] + [[v[r] for v in cols.values()] for r in range(len(index))]
        cells = [gap.join(x.center(k) for x, k in zip(line, w)) for line in body]
        rows[0].append(title.center(len(cells[0])))
        for row, c in zip(rows[1:], cells):
            row.append(c)
    widths = [max(len(r[j]) for r in rows) for j in range(len(rows[0]))]
    fmt = lambda r: " │ ".join(c.ljust(k) if j == 0 else c.center(k) for j, (c, k) in enumerate(zip(r, widths)))
    rule = "─┼─".join("─" * k for k in widths)
    return "\n".join([fmt(rows[0]), fmt(rows[1]), rule] + [fmt(r) for r in rows[2:]])


# ----------------------------------------------------------------------------------------------------------------------
# 10. Stripes: the stripe pattern C shared by the four cores, measured outside the scene's spectral patterns B
#     (image notebook Cell 5iii).
#
# Why: the synthetic cubes need the stripes the real cubes carry.
#      A stripe is an offset per detector element (column and band), the same in every line. The part shared by the
#      four cores (calibration or instrument bias) is not in the prediction (Section 8), whose reference errors differ
#      between runs. The scene is textured, with almost no homogeneous areas (Section 9), so the stripes are measured
#      against the scene's spectral patterns: SBSR at order N = 0 (Acito, Diani & Corsini 2011), which "allows
#      striping to be estimated and removed without any assumption about the spatial homogeneity of the scene".
#
# Data: the scene cubes of the four cores (Section 7), in R, kept bands; each reading's predicted noise (Section 8).
#
# Model: a reading is the sum of three parts:
#   S       scene                    spectra built from a few spectral patterns B, found after whitening.
#   C       stripe                   one value per column and band, the same in every line; mean over columns 0.
#   N       noise                    random from reading to reading.
#
# Steps (aim: B, C, and the checks that C is stripes, not rock)
#
#   1. Clean each cube (variance, clean).                        1. Impulse: a reading > 5 σ from the value the other
#                                                                   bands predict; σ = its predicted noise (Section 8).
#                                                                2. Impulses and saturated readings take that value.
#                                                                3. Why: a single spike would pull the patterns (step 2)
#                                                                   and the stripes (step 3) towards itself.
#
#   2. Patterns B (resid, hysime, basis).                        1. Each band divided by its noise level (whitening).
#                                                                2. HySime picks the patterns and their number k.
#                                                                3. Why: whitening stops the noisiest bands from
#                                                                   steering the patterns; HySime needs no tuning.
#
#   3. Stripe pattern (project, pattern).                        1. What B leaves out of each reading, averaged along
#                                                                   the track; each band's mean over columns removed.
#                                                                2. C: the four cores' patterns averaged (notebook).
#                                                                3. Why: the scene lies in B; what lies outside it and
#                                                                   is constant along the track is the stripe.
#
#   4. Checks (pattern_corr, half_corr).                         1. pattern_corr: each core's pattern against the
#                                                                   other cores' (1 = identical).
#                                                                2. half_corr: the same from opposite halves of the
#                                                                   lines; stripes agree, rock that changes along the
#                                                                   track does not.
#                                                                3. Limit: content constant along the whole track
#                                                                   (e.g. the tray's channel walls) passes both.
#
#   5. Form (halves_slope).                                      1. β: within each column, the pattern from the
#                                                                   brighter half of the lines against the darker.
#                                                                2. Additive stripes give β ≈ 0, stripes ∝ R β ≈ 1;
#                                                                   both lowered by noise.
#                                                                3. Why: shows whether a stripe grows with signal; the
#                                                                   Synthetic Noise notebook turns β into the form w.
#
# Returns: resid: noise of each reading (N, L).
#          variance: (V, ok): each reading's predicted noise variance (R²) and the readings predict uses.
#          clean: (cube, share replaced).
#          hysime: (E, order, k).
#          basis: ((E, s), k): the k patterns and the noise σ used to whiten.
#          project: the cube rebuilt from the patterns.
#          pattern: stripe pattern (x, λ).
#          pattern_corr: {core: correlation with the other cores}.
#          half_corr: (same, cross).
#          halves_slope: (β median over bands, β per band).
#          SOURCE: the core whose patterns B are used.
# Refs: Acito, Diani & Corsini 2011, IEEE TGRS 49(4), 1325–1342 (SBSR striping estimator); Bioucas-Dias & Nascimento
#       2008, IEEE TGRS 46(8), Alg. 1–2 (HySime); Zhuang & Ng 2023, IEEE TNNLS 34(8) (whitening before subspace
#       learning); Mahmood & Sears 2021, Remote Sens. Lett. 12(10), Sec. 2.3 (darker / brighter split).
# ----------------------------------------------------------------------------------------------------------------------


SOURCE = "Core 40"   # least-smeared core with both detectors usable (Core 30 is less smeared, but its SWIR has a
                     # timing fault)


def resid(X):
    """Noise of each reading (N, L), HySime Alg. 1: what is left after predicting each band from all the others
    (uncentred; the regression of Section 9)."""
    return _regress(X, centre=False)[0]


def variance(det, s, pool, pW, chunk=128):
    """(V, ok) for scene cube s (x, line, kept band). V: predicted noise variance of every reading (R², float32), the
    sum of predict's parts; readings predict skips (dead, saturated, filled) get their band's median.
    ok: the readings predict uses."""
    k, T = np.asarray(s["keep"]), s["R"].shape[1]
    V = np.full((s["R"].shape[0], T, int(k.sum())), np.nan, np.float32)
    for a in range(0, T, chunk):
        sl = slice(a, min(a + chunk, T))
        t, valid = predict(det, pool, pW, s, "R", lines=sl)
        V[:, sl] = np.where(valid[:, :, k], sum(np.nan_to_num(x[:, :, k]) for x in t.values()), np.nan)
    ok = ~np.isnan(V)
    return np.where(ok, V, np.nanmedian(V, (0, 1))), ok


def clean(c, var, force=None, z=5.0):
    """(cube, share replaced). A reading more than z σ (its predicted noise) away from the value the other bands
    predict is an impulse; it, and every reading in force (saturated), is replaced by that predicted value."""
    X = c.reshape(-1, c.shape[-1]).astype(np.float64)
    xi = resid(X)
    bad = np.abs(xi) > z * np.sqrt(var.reshape(X.shape))
    if force is not None:
        bad |= force.reshape(X.shape)
    return np.where(bad, X - xi, X).reshape(c.shape), float(bad.mean())


def hysime(X):
    """HySime Alg. 2: candidate patterns E (largest first), their order by Eq. 22, and k, the number worth keeping."""
    xi, N = resid(X), len(X)
    Ry, Rn, Rx = X.T @ X / N, xi.T @ xi / N, (X - xi).T @ (X - xi) / N
    E = np.linalg.eigh(Rx)[1][:, ::-1]
    d = -np.einsum("li,lm,mi->i", E, Ry, E) + 2 * np.einsum("li,lm,mi->i", E, Rn, E)
    return E, np.argsort(d), int((d < 0).sum())


def basis(X, white=True):
    """((E, s), k): the k main patterns E (L, k), found after dividing each band by its noise σ (s; whitening).
    white=False: no whitening (s = 1)."""
    s = np.sqrt((resid(X) ** 2).mean(0)) if white else np.ones(X.shape[1])
    E, order, k = hysime(X / s)
    return (E[:, np.sort(order[:k])], s), k


def project(c, B):
    """Cube c (…, L) reduced to the patterns of B = (E, s): whiten, project, un-whiten: ((c / s) E Eᵀ) · s."""
    E, s = B
    X = c.reshape(-1, c.shape[-1]).astype(np.float64)
    return ((X / s) @ E @ E.T * s).reshape(c.shape)


def pattern(c, B):
    """Stripe pattern of cube c (x, band): what the projection leaves out (c − project(c)), averaged along the track,
    with each band's mean removed."""
    p = (c - project(c, B)).mean(1)
    return p - p.mean(0)


def _corr(a, b):
    """Correlation of two patterns (x, band) across x, median over bands."""
    return float(np.median((a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))))


def pattern_corr(P):
    """For each core: how alike its pattern is to the other cores' (_corr, mean over the other cores). Near 1 → the
    pattern is shared."""
    return {n: float(np.mean([_corr(P[n], P[m]) for m in P if m != n])) for n in P}


def half_corr(R, B):
    """(same, cross) for cubes R {core: (x, line, L)}: how alike two cores' patterns are when each is made from half
    the lines, the same half (same) or opposite halves (cross); _corr, mean over core pairs and halves. Stripes along
    the whole track: cross ≈ same. Scene content that changes along the track: cross < same."""
    h = next(iter(R.values())).shape[1] // 2
    H = {(n, i): pattern(c[:, i * h:(i + 1) * h], B) for n, c in R.items() for i in (0, 1)}
    pairs = [(a, b) for a in R for b in R if a != b]
    same = np.mean([_corr(H[(a, i)], H[(b, i)]) for a, b in pairs for i in (0, 1)])
    cross = np.mean([_corr(H[(a, i)], H[(b, 1 - i)]) for a, b in pairs for i in (0, 1)])
    return float(same), float(cross)


def halves_slope(Y, Yp, level, use, lines=None):
    """(β median over bands, β per band). Y: cube (x, line, band); Yp: its projection on the patterns; level: (x, line)
    band-mean reflectance that splits each column's lines at its median; use: (x, band) elements to use; lines:
    (x, line) readings to use (None: all); columns with no usable line are left out. Per band, over columns:
    ΔP = P_bright − P_dark and z = P_mean · (R_bright − R_dark) / R_mean, both with their mean over columns removed;
    β = Σ ΔP·z / Σ z²."""
    r = Y - Yp
    lines = np.ones(level.shape, bool) if lines is None else lines
    has = lines.any(1)                                                 # columns with a usable line
    med = np.full((len(level), 1), np.nan)
    med[has] = np.nanmedian(np.where(lines, level, np.nan)[has], 1, keepdims=True)
    halves = [(lines & (level > med))[:, :, None], (lines & (level <= med))[:, :, None]]
    mean = lambda a, h: (a * h).sum(1) / np.maximum(h.sum(1), 1)
    (PB, RB), (PD, RD) = ((mean(r, h), mean(Y, h)) for h in halves)
    PB, PD = PB - PB.mean(0), PD - PD.mean(0)                          # each half's pattern, as pattern
    dP, z = PB - PD, (PB + PD) / 2 * (RB - RD) / np.clip((RB + RD) / 2, 0.02, None)
    beta = np.full(Y.shape[2], np.nan)
    for b in range(Y.shape[2]):
        u = use[:, b] & has
        if u.sum() < 10:
            continue
        dp, zz = dP[u, b] - dP[u, b].mean(), z[u, b] - z[u, b].mean()
        beta[b] = (dp * zz).sum() / (zz * zz).sum()
    return float(np.nanmedian(beta)), beta