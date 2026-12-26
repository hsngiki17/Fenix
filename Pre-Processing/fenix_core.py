"""
fenix_core: shared configuration, data loading and pre-processing for the FENIX frame-rate study.
One copy of every shared function, imported by the pipeline and diagnostics notebooks, so both run the same code.

Usage (Kaggle)
    import sys; sys.path[:0] = [f"{REPO}/Pre-Processing", REPO]
    import fenix_core as fx
    fx.setup()                    # provenance, header checks, data loading
    from fenix_core import *      # constants, data and functions into the notebook

Refresh after a pushed change (no kernel restart; loaded data are kept)
    !git -C {REPO} fetch -q <token URL> HEAD && git -C {REPO} merge -q --ff-only FETCH_HEAD
    importlib.reload(fx); from fenix_core import *
    Re-run fx.setup() only if sections 1–4 changed.

Conventions
    n      core name: "Core 30", "Core 40", "Core 50", "Core 60" (26.46, 35.21, 43.86, 52.63 fps; FPS[n]).
    det    detector: "VNIR" (CMOS, bands 0–173) or "SWIR" (MCT, bands 174–447); ARRAYS[det] = its band slice.
    Axes   (x, line, band): cross-track pixel, scan line (frame in dark / white), band. Per-pixel results: (x, band).
    Units  DN for raw and corrected readings; reflectance unitless (white panel = 1).

Sections
    1. Configuration         runs, paths, constants, plot styles
    2. Provenance            software versions and code commit
    3. Header checks         the scans differ only in frame rate
    4. Load raw data         image, dark and white cubes
    5. Dark frames           bit-8 correction, dark and white references, dark statistics
    6. White − dark          per-pixel response to the white panel
    7. 'Bad pixel' map       pixels flagged by the same test in all 4 cores
    8. Crop                  tray interior, the same for all 4 cores
    9. Neighbour prediction  MSS-BPR prediction of a reading from its neighbours
   10. Scene bit-8 fix       bit-8 correction of the SWIR scene (cached)
   11. Reflectance           (scene − dark) ÷ (white − dark) on the crop (cached)
   12. Fill                  'bad pixel' readings replaced by their MSS-BPR prediction (cached)
   13. Band trimming         bands kept where MR SNR ≥ 10 in every core (cached)

Refs
    Fischer et al. 2007; Kieffer 1996; EMVA 1288 Release 4.0 General (2021); Mahmood, Robin & Sears 2017;
    Gao et al. 2013; Skauli 2011; Thiele et al. 2021 (hylite); Sandve et al. 2013.
"""

import datetime
import hashlib
import json
import os
import pathlib
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version

import numpy as np
from scipy.ndimage import median_filter


# ----------------------------------------------------------------------------------------------------------------------
# 1. Configuration: runs, paths, output folder, constants and plot styles.
#
# Parameters
# - RUNS: four scans of the same core tray (AisaFENIX, LUMO Scanner, 2025-06-03). Labels (Core 30–60) are the scanning
#   speeds set for each run (units not in the headers); fps ≈ 0.88 × label in every run (26.46, 35.21, 43.86, 52.63).
# - CEIL: detector ceilings, VNIR 12-bit (4095), SWIR 16-bit (65535); confirmed in load().
# - INT: interior columns x = 1–382; edge columns 0, 383 left out of all statistics (SWIR edges sit ≈ 3 000 DN off;
#   diagnostics 'Dark threshold evidence'; Kieffer 1996: edges "must be isolated from the general statistics").
# - OUT: output folder (env var FENIX_OUT, or /kaggle/working/out).
# - Plot styles: STY (notebooks); GRSL, STYLE (paper: IEEE one column, serif 9 pt, Okabe–Ito colours with distinct
#   markers and line styles, readable in grayscale).
#
# Functions:
# 1. setup(): provenance, header checks and data loading, in that order.
#
# Used in: every section and notebook.
# ----------------------------------------------------------------------------------------------------------------------

DATA_ROOT = "/kaggle/input/datasets/areeshah/frame-rate-data/Frame Rate Data/Fenix"
RUNS = {"Core 30": (26.46, "Core_30_1_0m00_1m00_2025-06-03_16-06-58"),
        "Core 40": (35.21, "Core_40_1_0m00_1m00_2025-06-03_16-22-34"),
        "Core 50": (43.86, "Core_50_1_0m00_1m00_2025-06-03_16-33-46"),
        "Core 60": (52.63, "Core_60_1_0m00_1m00_2025-06-03_16-44-28")}
CORE_NAMES, FPS = list(RUNS), {n: v[0] for n, v in RUNS.items()}
PATHS = {n: {k: f"{DATA_ROOT}/{run}/capture/{p}{run}.hdr"
             for k, p in [("image", ""), ("dark", "DARKREF_"), ("white", "WHITEREF_")]}
         for n, (_, run) in RUNS.items()}
OUT = globals().get("OUT") or os.environ.get("FENIX_OUT", "/kaggle/working/out")

STY = [("-", "o"), ("--", "s"), ("-.", "^"), (":", "D")]
GRSL = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "lines.linewidth": 1, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600}
STYLE = [("#000000", "o", "-"), ("#E69F00", "s", "--"), ("#56B4E9", "^", "-."), ("#009E73", "D", ":")]

CEIL = {"VNIR": 4095, "SWIR": 65535}             # detector ceilings: VNIR 12-bit, SWIR 16-bit (as in hylite fenix.py)
INT = slice(1, 383)                              # interior columns; edges x = 0, 383 left out of all statistics

# Loaded state, set by setup(). Kept across importlib.reload(fenix_core), so refreshing the code does not reload
# the data (refresh cell in the notebooks); lru caches are rebuilt on reload.
HDR, cores, wl, r, ARRAYS, CEIL_B = (globals().get(k) for k in ("HDR", "cores", "wl", "r", "ARRAYS", "CEIL_B"))


def setup(out=None, verbose=True):
    """Provenance, header checks and data loading, in that order."""
    global OUT
    if out:
        OUT = out
    env = provenance()
    if verbose:
        print(json.dumps(env, indent=2))
    check_headers(verbose)
    load(verbose)


# ----------------------------------------------------------------------------------------------------------------------
# 2. Provenance: record the software and code version behind every run.
#
# Parameters
# - Saved: key package versions, Python, platform, run time (UTC) and the git commit of this file (OUT/provenance/
#   env.json), plus the full pip freeze (all_packages.txt). Sandve et al. 2013, rule 3: "Archive the Exact Versions of
#   All External Programs Used".
#
# Functions:
# 1. provenance(): writes both files; returns the env dictionary.
# 2. Helpers: _ver (package version), _git_commit (short commit hash).
#
# Used in: setup(); pipeline 'Export' (copied into preprocessing_output.json); refresh cells (_git_commit).
# Refs: Sandve et al. 2013, PLoS Comput. Biol. 9, e1003285.
# ----------------------------------------------------------------------------------------------------------------------

def _ver(p):
    try:
        return version(p)
    except PackageNotFoundError:
        return None


def _git_commit():
    try:
        out = subprocess.run(["git", "-C", str(pathlib.Path(__file__).resolve().parent), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True)
        return out.stdout.strip() or None
    except OSError:
        return None


def provenance():
    prov = pathlib.Path(OUT, "provenance")
    prov.mkdir(parents=True, exist_ok=True)
    env = {p: _ver(p) for p in ("numpy", "scipy", "pandas", "scikit-image", "matplotlib")}
    env |= {"python": sys.version.split()[0], "platform": platform.platform(),
            "run_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "fenix_core_commit": _git_commit()}
    (prov / "env.json").write_text(json.dumps(env, indent=2))
    (prov / "all_packages.txt").write_text(
        subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout)
    return env


# ----------------------------------------------------------------------------------------------------------------------
# 3. Header checks: the four scans differ only in frame rate.
#
# Parameters
# - fps in every header equals the run's frame rate ('fps2' must match).
# - tint1 (VNIR), tint2 (SWIR) and vimg2 (band split) equal in the image, dark and white of a run.
# - Integration times equal across runs within 0.01 %: SWIR tint2 differs by 0.006 % (12.9984 vs 12.9992 ms).
# - Header keys that differ between runs are printed, to show what changed besides fps.
# - Note: runs were acquired in frame-rate order (16:07 → 16:44), so frame rate and acquisition time cannot be separated.
#
# Functions:
# 1. header(p): single-line 'key = value' entries of an ENVI header.
# 2. check_headers(): runs the checks; sets HDR.
#
# Used in: setup(); load() (band split from HDR).
# ----------------------------------------------------------------------------------------------------------------------

def header(p):
    """Single-line 'key = value' entries of an ENVI header."""
    with open(p) as f:
        return {k.strip(): v.strip() for k, v in (line.split("=", 1) for line in f if "=" in line)}


def check_headers(verbose=True):
    global HDR
    missing = [p for d in PATHS.values() for p in d.values() if not os.path.exists(p)]
    assert not missing, f"missing files: {missing}"

    HDR = {n: {k: header(p) for k, p in PATHS[n].items()} for n in CORE_NAMES}
    for n in CORE_NAMES:
        for k, h in HDR[n].items():
            assert float(h["fps"]) == FPS[n] and h["fps2"] == h["fps"], f"{n} {k}: fps {h['fps']}, fps2 {h['fps2']}"
        for t in ("tint1", "tint2", "vimg2"):
            assert len({HDR[n][k][t] for k in HDR[n]}) == 1, f"{n}: {t} differs between image, dark and white"
    for t in ("tint1", "tint2"):
        v = np.array([float(HDR[n]["image"][t]) for n in CORE_NAMES])
        assert np.ptp(v) <= 1e-4 * v.mean(), f"{t} differs between runs: {v}"

    if verbose:
        print(f"{'core':8} {'fps':>6} {'tint1 (ms)':>10} {'tint2 (ms)':>10} {'SWIR T':>7}  start (UTC)")
        for n in CORE_NAMES:
            h = HDR[n]["image"]
            print(f"{n:8} {FPS[n]:>6} {float(h['tint1']):>10.4f} {float(h['tint2']):>10.4f} {h['SWIR temperature']:>7}  "
                  f"{h['Start Time'].split(':', 1)[1].strip()}")
        keys = set.intersection(*(set(HDR[n]["image"]) for n in CORE_NAMES))
        diff = sorted(k for k in keys if len({HDR[n]["image"][k] for n in CORE_NAMES}) > 1)
        print("\nHeader keys that differ between runs (image headers):")
        for k in diff:
            print(f"  {k}: " + " | ".join(HDR[n]["image"][k][:30] for n in CORE_NAMES))


# ----------------------------------------------------------------------------------------------------------------------
# 4. Load raw data: raw DN image, dark and white cubes of every scan, with checks.
#
# Parameters
# - Reader: read_envi (NumPy) instead of hylite 1.41 io.load (Thiele et al. 2021), which reads through spectral python
#   and is much slower; same axes and identical values (diagnostics 'Loader check', Core 30). Data stay uint16.
# - Axes: (x = 384 cross-track samples, line / frame, band), as in hylite.
# - Band split from the header: vimg2 = {175, 448} → first SWIR band index r = 174 (0-based).
# - Checks: 384 samples and identical wavelengths in every cube; no reading above its detector ceiling (CEIL);
#   image maximum > 1000 (raw DN, not reflectance).
#
# Functions:
# 1. envi_header(p): all header entries (multi-line values joined). Cube: data, header, wavelengths.
# 2. read_envi(hdr): one ENVI cube (bil, bsq or bip).
# 3. load(): loads all cubes; sets cores, wl, r, ARRAYS, CEIL_B; clears the caches.
#
# Used in: setup(); diagnostics 'Loader check'.
# Refs: Thiele et al. 2021, Ore Geol. Rev. 136, 104252 (hylite).
# ----------------------------------------------------------------------------------------------------------------------

_ENVI_DTYPE = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4", 14: "i8", 15: "u8"}


def envi_header(p):
    """All entries of an ENVI header, keys lower-case (as in spectral python); multi-line {...} values joined, braces
    removed. Lines without '=' (the 'ENVI' tag, blanks, comments) are skipped."""
    with open(p) as f:
        lines = iter(f.read().splitlines())
    out = {}
    for line in lines:
        if "=" not in line or line.lstrip().startswith(";"):
            continue
        key, val = (t.strip() for t in line.split("=", 1))
        if val.startswith("{"):
            while "}" not in val:
                val += " " + next(lines).strip()
            val = val[1:val.rindex("}")].strip()
        out[key.lower()] = val
    return out


class Cube:
    """Minimal ENVI cube: data (x = sample, line, band) as stored (raw DN), header and wavelengths."""

    def __init__(self, data, header):
        self.data, self.header = data, header

    def xdim(self):
        return self.data.shape[0]

    def ydim(self):
        return self.data.shape[1]

    def get_wavelengths(self):
        return np.array([float(v) for v in self.header["wavelength"].split(",")])


def read_envi(hdr):
    """Read an ENVI cube with NumPy: data (x = sample, line, band), dtype as stored. Same axes as hylite io.load."""
    h = envi_header(hdr)
    base = hdr[:-4]
    data_file = next(f for f in (base + ".raw", base + ".dat", base + ".img", base) if os.path.isfile(f))
    ns, nl, nb = int(h["samples"]), int(h["lines"]), int(h["bands"])
    dt = np.dtype(_ENVI_DTYPE[int(h["data type"])]).newbyteorder(">" if h.get("byte order", "0") == "1" else "<")
    a = np.fromfile(data_file, dtype=dt, count=ns * nl * nb, offset=int(h.get("header offset", 0)))
    il = h.get("interleave", "bsq").lower()
    a = {"bil": lambda: a.reshape(nl, nb, ns).transpose(2, 0, 1),
         "bsq": lambda: a.reshape(nb, nl, ns).transpose(2, 1, 0),
         "bip": lambda: a.reshape(nl, ns, nb).transpose(1, 0, 2)}[il]()
    return Cube(np.ascontiguousarray(a.astype(dt.newbyteorder("="))), h)


def load(verbose=True):
    global cores, wl, r, ARRAYS, CEIL_B

    cores = {n: {k: read_envi(p) for k, p in PATHS[n].items()} for n in CORE_NAMES}
    wl = np.asarray(cores[CORE_NAMES[0]]["image"].get_wavelengths())
    r = int(HDR[CORE_NAMES[0]]["image"]["vimg2"].strip("{} ").split(",")[0]) - 1     # first SWIR band (0-based)
    ARRAYS = {"VNIR": slice(0, r), "SWIR": slice(r, None)}
    CEIL_B = np.where(np.arange(wl.size) < r, CEIL["VNIR"], CEIL["SWIR"])
    dark.cache_clear(); ref.cache_clear(); defect_map.cache_clear(); scene_fix.cache_clear(); reflectance.cache_clear(); filled.cache_clear()
    band_snr.cache_clear(); keep_bands.cache_clear(); trimmed.cache_clear(); fill_mask.cache_clear()

    if verbose:
        print(f"{'core':8} {'fps':>6} | {'lines':>5} {'dark':>4} {'white':>5} | max DN VNIR, SWIR (image)")
    for n in CORE_NAMES:
        for k, c in cores[n].items():
            assert c.xdim() == 384, f"{n} {k}: {c.xdim()} cross-track samples"
            assert np.allclose(c.get_wavelengths(), wl), f"{n} {k}: wavelength mismatch"
            for det, sl in ARRAYS.items():
                assert c.data[:, :, sl].max() <= CEIL[det], f"{n} {k} {det}: reading above {CEIL[det]} DN"
        img = cores[n]["image"].data
        assert img.max() > 1000, f"{n}: image is not raw DN"
        if verbose:
            print(f"{n:8} {FPS[n]:>6} | {img.shape[1]:>5} {cores[n]['dark'].ydim():>4} {cores[n]['white'].ydim():>5} | "
                  f"{img[:, :, ARRAYS['VNIR']].max()}, {img[:, :, ARRAYS['SWIR']].max()}")
    if verbose:
        print(f"\nbands = {wl.size} ({wl[0]:.2f}–{wl[-1]:.2f} nm) | VNIR {r} bands ({wl[0]:.2f}–{wl[r - 1]:.2f} nm) | "
              f"SWIR {wl.size - r} bands ({wl[r]:.2f}–{wl[-1]:.2f} nm)")


# ----------------------------------------------------------------------------------------------------------------------
# 5. Dark frames: bit-8 correction, per-pixel dark and white references, and dark statistics.
#
# Parameters
# - Bit-8 window '128–384' DN from the pixel's median over its frames: halfway between a normal reading (0) and a bit-8
#   error (256), and between bit 8 and bit 9 (512); moved back only in the direction its own bit 8 allows. Safe in the
#   dark: noise σ ≈ 21.5 DN, so 128 DN ≈ 6σ (diagnostics). VNIR has no bit-8 errors.
# - Dark reference: mean of the bit-8 corrected frames; a raw median would be pulled up (≈ 9 of 10 jumps go upward).
# - White reference: VNIR mean; SWIR median of the raw frames: white σ ≈ 85 DN, so 128 DN ≈ 1.5σ, too close to correct
#   safely (diagnostics).
# - CUTS (SWIR, mean and noise): each inside a gap found in all 4 cores; VNIR has no gaps, so no cuts (diagnostics).
# - K_FRAME = 6: a frame jump counts if > 6 × band noise; normal noise reaches it less than once per core (diagnostics).
# - NOISE_CUT = 2.5: only pixels with robust noise ≤ 2.5 × band noise are tested for flashers (our choice; no gap).
#
# Functions:
# 1. bit8_fix(a): corrected frames and correction mask.
# 2. dark(n, det): dark frames (x, frame, band), SWIR bit-8 corrected; cached, read-only.
# 3. ref(n, kind, det): per-pixel dark or white reference (x, band); cached, read-only.
# 4. dark_stats(n, det): per-pixel dark mean and noise relative to the band median, and saturation.
#
# Used in: sections 6, 7, 9, 11; diagnostics 'Bit-8 evidence', 'Dark threshold evidence', 'White vs dark reference'.
# Refs: Fischer et al. 2007 (dark tests); Kieffer 1996 (band-normalized statistics, natural gaps).
# ----------------------------------------------------------------------------------------------------------------------

CUTS = {"mean": (-6000, 7500), "noise": (0.07, 10)}             # SWIR (low, high); VNIR: no cuts
K_FRAME, NOISE_CUT = 6, 2.5


def bit8_fix(a):
    """Undo bit-8 errors in repeated frames a (x, frame, band). Returns corrected frames and the correction mask."""
    dv = a - np.median(a, 1, keepdims=True)
    b8 = (a.astype(np.int64) >> 8) & 1
    down = (b8 == 1) & (dv > 128) & (dv < 384)
    up = (b8 == 0) & (dv < -128) & (dv > -384)
    return a - 256 * down + 256 * up, down | up


def _readonly(a):
    a.setflags(write=False)
    return a


@lru_cache(maxsize=None)
def dark(n, det):
    """Dark frames (x, frame, band): SWIR bit-8 corrected, VNIR raw. Cached, read-only."""
    a = cores[n]["dark"].data[:, :, ARRAYS[det]].astype(np.float64)
    return _readonly(bit8_fix(a)[0] if det == "SWIR" else a)


@lru_cache(maxsize=None)
def ref(n, kind, det):
    """Per-pixel reference (x, band): dark = mean of dark(); white = VNIR mean, SWIR median of raw frames. Cached."""
    if kind == "dark":
        return _readonly(dark(n, det).mean(1))
    A = cores[n]["white"].data[:, :, ARRAYS[det]].astype(np.float64)
    return _readonly(A.mean(1) if det == "VNIR" else np.median(A, 1))


def dark_stats(n, det):
    """Per-pixel dark statistics (x, band); band baselines from the interior columns (INT)."""
    a = dark(n, det)
    mu, s = a.mean(1), a.std(1, ddof=1)
    return {"mean": mu - np.median(mu[INT], 0), "noise": s / np.median(s[INT], 0),
            "sat": np.any(cores[n]["dark"].data[:, :, ARRAYS[det]] >= CEIL[det], 1)}


# ----------------------------------------------------------------------------------------------------------------------
# 6. White − dark: each pixel's response to the white panel, compared with its neighbouring columns.
#
# Parameters
# - Response = (white − dark) ÷ its band's median, so a normal pixel = 1.0. Kieffer 1996: a uniform source "minus the
#   dark level and is band-normalized it represents the raw responsivity of the detector".
# - HP_K = 5: deviation from the median of 5 neighbouring columns (same band) removes the panel's uneven lighting across
#   the track; the smallest window that flags the same pixels as 7, 9 and 11 (diagnostics). Idea from EMVA 1288 §8.1
#   ("to show the properties of the camera rather than the properties of an imperfect illumination system"); EMVA
#   smooths in 2-D, ours along x only, because the other axis is spectral (real signal, not lighting).
# - WCUTS (% deviation): SWIR −25 / +7, VNIR −20; each inside a gap found in all 4 cores; no VNIR high cut (no common
#   gap) (diagnostics).
# - Pixels at the detector ceiling in any white or dark frame: response not measurable → NaN.
#
# Functions:
# 1. wd_mean(n, det): band-normalized response (x, band), and the clipped-pixel mask.
# 2. prnu_dev(n, det, k): % deviation from the k-column median; clipped pixels NaN.
#
# Used in: sections 7, 9; diagnostics 'White − dark threshold evidence'.
# ----------------------------------------------------------------------------------------------------------------------

WCUTS = {"SWIR": (-25, 7), "VNIR": (-20, np.inf)}               # % deviation (low, high)
HP_K = 5


def wd_mean(n, det):
    """Band-normalized white − dark (x, band), and mask of pixels clipped in any white or dark frame."""
    sl = ARRAYS[det]
    P = ref(n, "white", det) - ref(n, "dark", det)
    sat = (cores[n]["white"].data[:, :, sl] >= CEIL[det]).any(1) | (cores[n]["dark"].data[:, :, sl] >= CEIL[det]).any(1)
    return P / np.median(P[INT], 0), sat


def prnu_dev(n, det, k=HP_K):
    """% deviation (x, band) of each pixel from the median of k neighbouring columns (same band); clipped pixels NaN."""
    Pn, sat = wd_mean(n, det)
    dev = 100 * (Pn - median_filter(Pn, size=(k, 1), mode="nearest"))
    dev[sat] = np.nan
    return dev


# ----------------------------------------------------------------------------------------------------------------------
# 7. 'Bad pixel' map: pixels flagged by the dark and 'white − dark' tests in all 4 cores.
#
# Parameters
# - Dark tests (Fischer et al. 2007): hot / cold (CUTS["mean"]), noisy / stuck (CUTS["noise"]), flasher (quiet
#   pixel with > K_FRAME × band-noise jumps in ≥ 2 frames): SWIR only. sat (detector ceiling in any frame): both
#   detectors. VNIR has no gaps, so no cuts (section 5).
# - 'White − dark' tests (Kieffer 1996): low / over (WCUTS; over: SWIR only), sat (response not measurable).
# - Flagged by the same test in all 4 cores: the mask is the same at every frame rate; pixels flagged in some cores stay in the data
#   (any frame-rate effect stays in the noise).
# - All flagged pixels are masked: reflectance cancels offset and gain only for a 'linear' pixel, which two points (dark, white)
#   cannot test; sat, stuck, noisy and flashing pixels are not corrected by it at all. Kieffer 1996: "It is critical to
#   understand which elements are suspect to avoid misleading results".
#
# Functions:
# 1. dark_flags(n), white_flags(n): flagged pixels {(x, band)} per test, core n (interior columns).
# 2. defect_map(): 'bad' pixels, and the per-core flags behind them (per test); cached, read-only.
# 3. defect_mask(det): the map as a boolean array (x, band) over the detector's bands.
#
# Used in: sections 9–12; pipeline 'Bad pixels' map, 'Crop'; diagnostics 'Q, W evidence', 'Scene bit-8 evidence'.
# ----------------------------------------------------------------------------------------------------------------------

DARK_TESTS = ("hot", "cold", "noisy", "stuck", "sat", "flasher")
WHITE_TESTS = ("low", "over", "sat")


def _pixels(mask, sl):
    """(x, band) pairs of a boolean (interior x, detector band) mask, in full-cube indices."""
    return {(int(x) + INT.start, int(b) + sl.start) for x, b in np.argwhere(mask)}


def dark_flags(n):
    """Flagged pixels {(x, band)} per dark test for core n, interior columns only."""
    out = {k: set() for k in DARK_TESTS}
    for det, sl in ARRAYS.items():
        st = {k: v[INT] for k, v in dark_stats(n, det).items()}
        tests = {"sat": st["sat"]}                                           # both detectors
        if det == "SWIR":                                                    # SWIR only
            a = dark(n, det)[INT]
            d, ms = np.abs(a - np.median(a, 1, keepdims=True)), np.median(a.std(1, ddof=1), 0)
            quiet = 1.4826 * np.median(d, 1) / ms <= NOISE_CUT
            tests |= {"hot": st["mean"] > CUTS["mean"][1], "cold": st["mean"] < CUTS["mean"][0],
                      "noisy": st["noise"] > CUTS["noise"][1], "stuck": st["noise"] < CUTS["noise"][0],
                      "flasher": quiet & ((d > K_FRAME * ms).sum(1) >= 2)}
        for k, m in tests.items():
            out[k] |= _pixels(m, sl)
    return out


def white_flags(n):
    """Flagged pixels {(x, band)} per white − dark test for core n, interior columns only."""
    out = {k: set() for k in WHITE_TESTS}
    for det, sl in ARRAYS.items():
        dev = prnu_dev(n, det)[INT]                                          # clipped pixels NaN
        lo, hi = WCUTS[det]
        for k, m in (("low", dev <= lo), ("over", dev >= hi), ("sat", np.isnan(dev))):
            out[k] |= _pixels(m, sl)
    return out


@lru_cache(maxsize=None)
def defect_map():
    """'Bad' pixels (flagged by the same test in all 4 cores) and the per-core flags behind them. Cached, read-only."""
    DK = {n: {k: frozenset(v) for k, v in dark_flags(n).items()} for n in CORE_NAMES}
    WK = {n: {k: frozenset(v) for k, v in white_flags(n).items()} for n in CORE_NAMES}
    dfix = {k: frozenset.intersection(*(DK[n][k] for n in CORE_NAMES)) for k in DARK_TESTS}
    wfix = {k: frozenset.intersection(*(WK[n][k] for n in CORE_NAMES)) for k in WHITE_TESTS}
    pixels = tuple(sorted(frozenset().union(*dfix.values(), *wfix.values())))
    assert all(INT.start <= x < INT.stop for x, _ in pixels), "'bad' pixel at an edge column"
    return {"pixels": pixels, "dark_fixed": dfix, "white_fixed": wfix, "dark_flags": DK, "white_flags": WK}


def defect_mask(det):
    """'Bad' pixels as a boolean array (x, band) over the bands of detector det."""
    b0, b1, _ = ARRAYS[det].indices(wl.size)
    m = np.zeros((cores[CORE_NAMES[0]]["dark"].data.shape[0], b1 - b0), bool)
    for x, b in defect_map()["pixels"]:
        if b0 <= b < b1:
            m[x, b - b0] = True
    return m


# ----------------------------------------------------------------------------------------------------------------------
# 8. Crop: tray interior (core pieces, wooden dividers, trough bottoms), the same for all 4 cores.
#
# Parameters
# - Columns x 35–284: 5 pixels inside the tray walls (x = 30, 290), and the empty fifth slot removed.
# - Lines 130–609: leaves out the glare on the top wooden strip.
# - Chosen by eye from the raw true-colour view (diagnostics). The cores are offset by ≤ 2 lines / 2 columns
#   (registration check, to be repeated in the clustering notebook), within the 5-pixel margin.
#
# Used in: sections 9–12; pipeline 'Crop'; diagnostics 'Crop view'.
# ----------------------------------------------------------------------------------------------------------------------

LINE_START, LINE_END = 130, 610
COL_START, COL_END = 30 + 5, 290 - 5
CROP_X, CROP_L = slice(COL_START, COL_END), slice(LINE_START, LINE_END)


# ----------------------------------------------------------------------------------------------------------------------
# 9. Neighbour prediction (MSS-BPR): predict a reading from its pixel's nearby bands, scaled by the band ratios of its
#    neighbouring columns (Fischer et al. 2007, Eqs. 3–5). Used by the scene bit-8 correction and the fill.
#
# Parameters
# - MSS_QW: Q nearest bands and W neighbouring columns on each side: VNIR (8, 20), SWIR (8, 10). Smallest prediction
#   error over the first 5 scene lines (Fischer: "a quick statistical test over the first few frames of data"), within
#   Fischer's limits: "W should not be set less than two and Q should not be set less than four"; W > 20 "begins to
#   lose focus on the local statistics".
# - Fully calibrated input (Fischer: "it is best to use fully calibrated data"); saturated, 'bad' and ≤ 0 readings NaN,
#   NaN neighbours skipped; each detector separately.
# - PAD = 20 (≥ largest W): crop widened by PAD columns (CROP_XW), so edge pixels have neighbours on both sides;
#   IN_CROP selects the crop inside it.
#
# Functions:
# 1. flatfield(n, det): dark reference and band-normalized white − dark.
# 2. calibrated(A, D, P, bad, det): fully calibrated copy of raw DN.
# 3. predict_all(Y, Q, W): prediction for every reading; predict_at(Y, xi, ti, bi, Q, W): at selected readings.
# 4. Helpers: shift, nanmed0 (median ignoring NaN), pmap (parallel over cores).
#
# Used in: sections 10, 12; diagnostics 'Q, W evidence'.
# ----------------------------------------------------------------------------------------------------------------------

MSS_QW = {"VNIR": (8, 20), "SWIR": (8, 10)}
PAD = 20
CROP_XW, IN_CROP = slice(COL_START - PAD, COL_END + PAD), slice(PAD, -PAD)


def pmap(f, items):
    """f over items in parallel threads; results in input order."""
    with ThreadPoolExecutor(max(1, min(len(items), os.cpu_count() or 1))) as ex:
        return list(ex.map(f, items))


def flatfield(n, det):
    """Dark reference D (ref) and band-normalized white − dark P (x, band); clipped or non-positive P → NaN."""
    Pn, sat = wd_mean(n, det)
    return ref(n, "dark", det), np.where(sat | ~(Pn > 0), np.nan, Pn)


def calibrated(A, D, P, bad, det):
    """Fully calibrated copy (x, line, band) of raw DN A; saturated, defective and ≤ 0 readings → NaN."""
    Y = A.astype(np.float64)
    Y[A >= CEIL_B[ARRAYS[det]]] = np.nan
    Y = (Y - D[:, None]) / P[:, None]
    Y[np.broadcast_to(bad[:, None], Y.shape) | ~(Y > 0)] = np.nan
    return Y.astype(np.float32)


def shift(Y, k, axis):
    """Value at index + k along axis; NaN outside the array."""
    S = np.full_like(Y, np.nan)
    src, dst = [slice(None)] * Y.ndim, [slice(None)] * Y.ndim
    src[axis], dst[axis] = (slice(k, None), slice(None, -k)) if k > 0 else (slice(None, k), slice(-k, None))
    S[tuple(dst)] = Y[tuple(src)]
    return S


def nanmed0(S):
    """Median along axis 0 ignoring NaN (sorted: NaN last); faster than np.nanmedian."""
    S, n = np.sort(S, 0), np.isfinite(S).sum(0)
    m = 0.5 * (np.take_along_axis(S, np.maximum((n - 1) // 2, 0)[None], 0)[0]
               + np.take_along_axis(S, (n // 2)[None], 0)[0])
    m[n == 0] = np.nan
    return m


def predict_all(Y, Q, W, block=20):
    """MSS-BPR prediction (Eqs. 3–5) for every reading of Y (x, line, band), in blocks of lines."""
    out = np.full_like(Y, np.nan)
    for s in range(0, Y.shape[1], block):
        y = Y[:, s:s + block]
        new = []
        for k in [*range(-Q, 0), *range(1, Q + 1)]:
            R = y / shift(y, k, 2)
            b2br = nanmed0(np.stack([shift(R, d, 0) for d in [*range(-W, 0), *range(1, W + 1)]]))   # Eq. 3
            new.append(shift(y, k, 2) * b2br)                                                       # Eq. 4
        out[:, s:s + block] = nanmed0(np.stack(new))                                                # Eq. 5
    return out


def predict_at(Y, xi, ti, bi, Q, W):
    """MSS-BPR prediction (Eqs. 3–5) at readings (xi, ti, bi) of Y (x, line, band)."""
    Yp = np.pad(Y, ((W, W), (0, 0), (Q, Q)), constant_values=np.nan)
    X = xi[:, None] + W + np.r_[-W:0, 1:W + 1][None]
    t, b = ti[:, None], bi[:, None] + Q
    new = []
    for k in [*range(-Q, 0), *range(1, Q + 1)]:
        with np.errstate(invalid="ignore", divide="ignore"):
            b2br = nanmed0((Yp[X, t, b] / Yp[X, t, b + k]).T)                                     # Eq. 3
        new.append(Yp[xi + W, ti, bi + Q + k] * b2br)                                              # Eq. 4
    return nanmed0(np.stack(new))                                                                  # Eq. 5


# ----------------------------------------------------------------------------------------------------------------------
# 10. Scene bit-8 correction: undo the ±256 DN bit-8 errors in the SWIR scene readings.
#
# Parameters
# - Reference value: the reading's MSS-BPR prediction from its neighbours (section 9; Q, W = MSS_QW["SWIR"]), since
#   scene lines are not repeated like dark frames.
# - B8_WINDOW = 128–384 DN: halfway between a normal reading (0) and a bit-8 error (256), and between bit 8 and bit 9
#   (512), as in bit8_fix (section 5).
# - A reading is moved only in the direction its own bit 8 allows (1: too high; 0: too low); readings without a
#   prediction are left as they are.
# - Corrected, not masked: ≈ 10 % of SWIR readings are affected, too many to mask.
#
# Functions:
# 1. bit8_scene(A, D, P, bad, det, Q, W, window): corrected DN, correction mask and residual (DN) of raw DN A.
# 2. scene_fix(n): crop of core n (uint16) with SWIR corrected, and the correction mask; saved to
#    OUT/scene_fix_<core>.npz and reused while its inputs are unchanged (_fingerprint); cached, read-only.
#
# Used in: pipeline 'Reflectance'; diagnostics 'Scene bit-8 evidence'.
# ----------------------------------------------------------------------------------------------------------------------

B8_WINDOW = (128, 384)                                          # DN: |residual| range treated as one bit-8 error


def bit8_scene(A, D, P, bad, det, Q, W, window=B8_WINDOW):
    """Bit-consistent bit-8 correction of raw DN A (x, line, band) of one detector. Returns corrected DN, mask, residual."""
    t, t_max = window
    Y = calibrated(A, D, P, bad, det)
    res = (Y - predict_all(Y, Q, W)) * P[:, None]                                    # residual in DN
    b8 = (A.astype(np.int64) >> 8) & 1
    down = (b8 == 1) & (res > t) & (res < t_max)
    up = (b8 == 0) & (res < -t) & (res > -t_max)
    return A.astype(np.float64) - 256 * down + 256 * up, down | up, res


def _fingerprint(*arrs):
    """Short hash of the inputs, so saved results are reused only if the inputs are unchanged."""
    h = hashlib.sha1()
    for a in arrs:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=None)
def scene_fix(n):
    """Crop (x, line, band) as uint16 with SWIR bit-8 corrected, and the correction mask (x, line, SWIR band)."""
    det = "SWIR"
    sl, (Q, W) = ARRAYS[det], MSS_QW[det]
    D, P = flatfield(n, det)
    bad = defect_mask(det)
    key = _fingerprint(D[CROP_XW], P[CROP_XW], bad[CROP_XW], np.array([Q, W, *B8_WINDOW]))
    f = pathlib.Path(OUT, f"scene_fix_{n.replace(' ', '_')}.npz")
    if f.exists():
        z = np.load(f)
        if str(z["key"]) == key:
            mask = np.unpackbits(z["mask"], count=int(z["n"])).reshape(tuple(z["shape"])).astype(bool)
            return _readonly(z["scene"]), _readonly(mask)
    Af, m, _ = bit8_scene(cores[n]["image"].data[CROP_XW, CROP_L, sl], D[CROP_XW], P[CROP_XW], bad[CROP_XW], det, Q, W)
    scene = np.array(cores[n]["image"].data[CROP_X, CROP_L, :], dtype=np.uint16)
    scene[:, :, sl] = Af[IN_CROP].astype(np.uint16)
    mask = m[IN_CROP]
    pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
    np.savez(f, scene=scene, mask=np.packbits(mask), n=mask.size, shape=mask.shape, key=key)
    return _readonly(scene), _readonly(mask)


# ----------------------------------------------------------------------------------------------------------------------
# 11. Reflectance: R = (scene − dark) ÷ (white − dark) on the crop, per core.
#
# Parameters
# - White panel assumed to reflect 100 % at every wavelength (no panel calibration applied).
# - Scene: scene_fix(n) (section 10). Dark: mean of the bit-8 corrected frames; white: VNIR mean, SWIR median of the raw
#   frames (ref, section 5).
# - NaN: saturated scene readings; pixels with clipped references or white − dark ≤ 0; 'bad pixels' (section 7) in
#   every line (filled in section 12).
# - Number of white frames rises with frame rate (18 → 35), so the white reference gets less noisy; kept as a real
#   frame-rate effect of the acquisition.
#
# Functions:
# 1. reflectance(n): float32 (x, line, band) on the crop; cached, read-only.
#
# Used in: pipeline 'Reflectance', 'Fill'; diagnostics 'Reflectance views'.
# ----------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def reflectance(n):
    """Reflectance (x, line, band) on the crop, float32; 'bad pixels' and invalid readings NaN. Cached, read-only."""
    raw = scene_fix(n)[0].astype(np.float32)
    R = np.empty_like(raw)
    for det, sl in ARRAYS.items():
        d = ref(n, "dark", det)[CROP_X].astype(np.float32)
        den = ref(n, "white", det)[CROP_X].astype(np.float32) - d
        clip = ((cores[n]["white"].data[CROP_X, :, sl] >= CEIL[det]).any(1)
                | (cores[n]["dark"].data[CROP_X, :, sl] >= CEIL[det]).any(1))
        den[clip | (den <= 0)] = np.nan
        R[:, :, sl] = (raw[:, :, sl] - d[:, None]) / den[:, None]
    R[raw >= CEIL_B] = np.nan
    for x, b in defect_map()["pixels"]:
        if CROP_X.start <= x < CROP_X.stop:
            R[x - CROP_X.start, :, b] = np.nan
    return _readonly(R)


# ----------------------------------------------------------------------------------------------------------------------
# 12. Fill: replace the 'bad pixel' readings (NaN in the reflectance) by their MSS-BPR prediction, so every later step
#    gets a complete cube.
#
# Parameters
# - Q, W = MSS_QW (section 9); each detector separately; missing neighbours skipped.
# - Filled readings are flagged, not hidden: filled values are 'estimates', smoother than measurements, so statistics
#   and metrics exclude them. Kieffer 1996: data should be "accompanied by information unambiguously indicating which
#   data have been replaced".
#
# Functions:
# 1. filled(n): reflectance cube of core n with every NaN reading filled; asserted free of NaN.
# 2. fill_mask(): filled readings, (x, band) on the crop; the same in every line and core.
#
# Used in: pipeline 'Fill', 'Band trimming', 'Export'; diagnostics 'Band trimming'.
# ----------------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def filled(n):
    """Reflectance (x, line, band) with every NaN reading replaced by its MSS-BPR prediction. Cached, read-only."""
    R = reflectance(n)
    out = np.array(R)
    for det, sl in ARRAYS.items():
        b0 = sl.indices(wl.size)[0]
        Y, (Q, W) = R[:, :, sl], MSS_QW[det]
        xi, ti, bi = np.nonzero(~np.isfinite(Y))
        out[xi, ti, bi + b0] = predict_at(Y, xi, ti, bi, Q, W)
    assert np.isfinite(out).all(), f"{n}: readings left unfilled"
    return _readonly(out)


@lru_cache(maxsize=None)
def fill_mask():
    """Filled readings, (x, band) on the crop: True = filled (predicted), the same in every line and core. Read-only."""
    m = np.zeros((CROP_X.stop - CROP_X.start, wl.size), bool)
    for x, b in defect_map()["pixels"]:
        if CROP_X.start <= x < CROP_X.stop:
            m[x - CROP_X.start, b] = True
    return _readonly(m)


# ----------------------------------------------------------------------------------------------------------------------
# 13. Band trimming: drop 'low-SNR' bands at each detector's 'ends' (same bands for every core).
#
# Parameters
# - SNR_MIN = 10 (see 'pipeline' & 'diagnostics').
# - D_MR = 3 (our choice): noise correlated only with near bands, so only "a few diagonals" of the noise covariance are
#   estimated (Mahmood et al. 2017; their simulations use 1).
# - Columns with filled readings excluded: filled values are not 'measurements' (section 12).
#
# Functions:
# 1. band_snr(n, d): SNR of all 448 bands of core n: band mean ÷ MR noise std, VNIR and SWIR separately, filled cube.
# 2. keep_bands(snr_min): indices of the kept bands (SNR ≥ snr_min in every core, trimmed from the ends inward).
# 3. trimmed(n): filled reflectance cube of core n, kept bands only.
# 4. fill_mask_trimmed(): fill mask (section 12), kept bands only.
#
# Used in: pipeline 'Band trimming', 'Export'; diagnostics 'Band trimming'.
# ----------------------------------------------------------------------------------------------------------------------

SNR_MIN, D_MR = 10, 3


@lru_cache(maxsize=None)
def band_snr(n, d=D_MR):
    """SNR of all 448 bands of core n: band mean ÷ MR noise std, each detector separately, on the filled cube; columns
    with filled readings left out. Cached, read-only."""
    F, FM = filled(n), fill_mask()
    snr = []
    for sl in ARRAYS.values():
        X = F[:, :, sl][~FM[:, sl].any(1)].reshape(-1, F[:, :, sl].shape[-1]).astype(np.float64)
        N, m = X.shape
        mu = X.mean(0); Xc = X - mu
        G = Xc.T @ Xc
        P = np.linalg.inv(G + 1e-12 * np.trace(G) / m * np.eye(m))           # tiny ridge: inverse always exists
        B = P / np.diag(P)                                                    # residuals = Xc @ B
        R = B.T @ G @ B / N                                                   # residual moments (Eq. 20)
        I, J = np.array([(k, k + s) for s in range(d + 1) for k in range(m - s)]).T
        off = (I != J)[:, None]
        A = (B[np.ix_(I, I)] * B[np.ix_(J, J)] + off * B[np.ix_(J, I)] * B[np.ix_(I, J)]).T
        var = np.linalg.solve(A, R[I, J])[I == J]                             # Eq. 22; diagonal = noise variance
        assert np.all(var > 0), "MR gave a non-positive noise variance"
        snr.append(mu / np.sqrt(var))
    return _readonly(np.concatenate(snr))


@lru_cache(maxsize=None)
def keep_bands(snr_min=SNR_MIN):
    """Indices of the bands kept: SNR ≥ snr_min in every core, each detector trimmed from its ends inward."""
    ok = np.all([band_snr(n) >= snr_min for n in CORE_NAMES], 0)
    keep = []
    for det, sl in ARRAYS.items():
        b0, b1, _ = sl.indices(wl.size)
        o = ok[b0:b1]
        assert o.any(), f"no {det} band reaches SNR {snr_min}"
        keep.append(np.arange(b0 + np.argmax(o), b1 - np.argmax(o[::-1])))
    return _readonly(np.concatenate(keep))


def fill_mask_trimmed():
    """fill_mask() on the kept bands, (x, kept band)."""
    return fill_mask()[:, keep_bands()]


@lru_cache(maxsize=None)
def trimmed(n):
    """Filled reflectance cube of core n with the kept bands only (x, line, kept band). Cached, read-only."""
    return _readonly(filled(n)[:, :, keep_bands()])