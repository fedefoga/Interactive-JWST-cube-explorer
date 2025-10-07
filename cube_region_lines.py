#!/usr/bin/env python3
# ============================================================
# JWST IFU quick-look: spectrum extraction + peak selection
# - Reads NIRSpec/MIRI cubes
# - Extracts 1D spectra in circular apertures
# - Resamples with flux-conserving resampler
# - Finds/fit lines; shows image collapsed in fitted window
# - Caches cube data to avoid repeated FITS opens
# ============================================================

# ----------------------- Imports ----------------------------
from pathlib import Path
import numpy as np
import warnings
import time, gc

# Stable backend on macOS to avoid Cocoa timer crashes
import matplotlib

if matplotlib.get_backend().lower().startswith("macosx"):
    matplotlib.use("TkAgg", force=True)

import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider, Button, RangeSlider
from matplotlib.backend_bases import MouseButton
from matplotlib.patches import Circle
import matplotlib.collections as mcoll

from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.visualization import ZScaleInterval, AsinhStretch, ImageNormalize
import astropy.units as u

from jwst.residual_fringe.utils import fit_residual_fringes_1d as rf1d
from scipy.signal import find_peaks, medfilt
from astropy.modeling import models, fitting as am_fitting

from specutils.manipulation import FluxConservingResampler
from specutils import Spectrum
from specutils.fitting import fit_generic_continuum  # (unused, kept for parity)

from scipy import ndimage as ndi
from astropy.stats import sigma_clip

# -----------------------------------------------------------


# ----------------------- User inputs -----------------------
stage3_folder = "testing"
nirspec_path = Path(
    f"/Users/ffogantini/Documents/ULX/JWST/nirspec/stage3/{stage3_folder}"
)
mirimrs_path = Path(
    f"/Users/ffogantini/Documents/ULX/JWST/miri/mrs/stage3/{stage3_folder}"
)
ra_center = "08h19m28.9835s"
dec_center = "+70d42m18.996s"
# -----------------------------------------------------------


# ---------------------- Instrument config ------------------
channel_configs = {
    "0": {
        "pixel_scale": 0.100,
        "sub_bands": {"F290LP": (2.87, 5.27)},
        "instrument": "NIRSpec",
    },
    "1": {
        "pixel_scale": 0.196,
        "sub_bands": {
            "SHORT": (4.90, 5.74),
            "MEDIUM": (5.66, 6.63),
            "LONG": (6.53, 7.65),
        },
        "instrument": "MIRI",
    },
    "2": {
        "pixel_scale": 0.196,
        "sub_bands": {
            "SHORT": (7.51, 8.77),
            "MEDIUM": (8.67, 10.13),
            "LONG": (10.01, 11.70),
        },
        "instrument": "MIRI",
    },
    "3": {
        "pixel_scale": 0.245,
        "sub_bands": {
            "SHORT": (11.55, 13.47),
            "MEDIUM": (13.34, 15.57),
            "LONG": (15.41, 17.98),
        },
        "instrument": "MIRI",
    },
    "4": {
        "pixel_scale": 0.273,
        "sub_bands": {
            "SHORT": (17.70, 20.95),
            "MEDIUM": (20.69, 24.48),
            "LONG": (24.40, 27.00),
        },
        "instrument": "MIRI",
    },
}


def existing(path):
    return path.exists() and path.is_file()


# -----------------------------------------------------------


# ------------------ Discover available cubes ----------------
cubes = []
nirs_suffix = ""
miri_suffix = "_wcs"

nrs_path = nirspec_path / f"f290lp_g395m-f290lp_s3d{nirs_suffix}.fits"
if existing(nrs_path):
    cubes.append(dict(label="NIRSpec F290LP", chan="0", sub="F290LP", path=nrs_path))
for ch in ["1", "2", "3", "4"]:
    for band in ["short", "medium", "long"]:
        p = mirimrs_path / f"Level3_ch{ch}-{band}_s3d{miri_suffix}.fits"
        if existing(p):
            cubes.append(
                dict(
                    label=f"MIRI CH{ch} / {band.upper()}",
                    chan=ch,
                    sub=band.upper(),
                    path=p,
                )
            )
if not cubes:
    raise SystemExit(f"No *_s3d.fits cubes found under {nirspec_path} or {mirimrs_path}")
LABEL_TO_INDEX = {c["label"]: i for i, c in enumerate(cubes)}
# -----------------------------------------------------------


# --------------------------- State -------------------------
STATE = {
    "index": 0,
    "channel": cubes[0]["chan"],
    "sub_band": cubes[0]["sub"],
    "lambda_start": channel_configs[cubes[0]["chan"]]["sub_bands"][cubes[0]["sub"]][0],
    "lambda_end": channel_configs[cubes[0]["chan"]]["sub_bands"][cubes[0]["sub"]][1],
    "wave_min": None,
    "wave_max": None,
    "z_contrast": 1.0,
    "asinh_a": 1.0,
    "cmap": "turbo",
    "interpolation": "nearest",
    "upsample": 1,  # 1 = native, 2/3/4 = pre-interpolated zoom
    "sky_radius_pixel": 5,
    "sky_pixel_scale": channel_configs[cubes[0]["chan"]]["pixel_scale"],
    "prominence": 1.0,
    "sb_range": (0.0, 1.0),
    "lambda_array_full": None,
    "lambda_array_rebin": None,
    "spectrum_array_full": None,
    "spectrum_array_rebin": None,
    "continuum_array_rebin": None,
    "spectrum_array_norm": None,
    "peaks_idx": None,
    "peaks_scat": None,
    "line_fit_center": None,
    "line_fit_fwhm": None,
    "sky_center": SkyCoord(ra_center, dec_center, frame="icrs"),
    "wcs2d": None,
    "rebin_factor": 1,
    "current_peak": None,
    "current_lambda": None,
}
# -----------------------------------------------------------


# --------------------- Small utilities ---------------------
def current_lambda_limits():
    lam0, lam1 = STATE["lambda_start"], STATE["lambda_end"]
    wmin = STATE["wave_min"] if STATE["wave_min"] is not None else lam0
    wmax = STATE["wave_max"] if STATE["wave_max"] is not None else lam1
    return lam0, lam1, wmin, wmax


def fmt(x, nd):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "na"


def _clear_peak_scat():
    """Remove any existing peak scatter(s) from ax_spec to avoid stale pick targets."""
    if STATE.get("peaks_scat") is not None:
        try:
            STATE["peaks_scat"].remove()
        except Exception:
            pass
    for coll in list(ax_spec.findobj(mcoll.PathCollection)):
        try:
            coll.remove()
        except Exception:
            continue
    STATE["peaks_scat"] = None
    STATE["peaks_idx"] = np.array([], dtype=int)


def reanchor_peak(prev_mu, prev_fwhm, lam_rebin, spec_norm):
    if (
        (prev_mu is None)
        or (lam_rebin is None)
        or (spec_norm is None)
        or (len(lam_rebin) < 3)
    ):
        return None
    dlam = float(np.median(np.diff(lam_rebin)))
    half = max(2.5 * (prev_fwhm if (prev_fwhm and prev_fwhm > 0) else dlam), 3.0 * dlam)
    m = (lam_rebin >= prev_mu - half) & (lam_rebin <= prev_mu + half)
    if not np.any(m):
        return int(np.argmin(np.abs(lam_rebin - prev_mu)))
    xw = lam_rebin[m]
    yw = np.where(np.isfinite(spec_norm[m]), spec_norm[m], 0.0)
    peaks, props = find_peaks(yw, prominence=0)
    if peaks.size == 0:
        return np.flatnonzero(m)[int(np.argmin(np.abs(xw - prev_mu)))]
    prom = props.get("prominences", np.zeros_like(peaks, dtype=float))
    order = np.lexsort((np.abs(xw[peaks] - prev_mu), -prom))
    best_local = peaks[order[0]]
    full_idx = np.flatnonzero(m)[best_local]
    return int(full_idx)


def nanzoom(img, zoom, order=3):
    """Zoom a 2D array preserving NaNs via normalized convolution."""
    if zoom == 1:
        return img
    valid = np.isfinite(img).astype(float)
    img0 = np.nan_to_num(img, nan=0.0)
    num = ndi.zoom(img0 * valid, zoom=zoom, order=order, prefilter=(order > 1))
    den = ndi.zoom(valid, zoom=zoom, order=order, prefilter=(order > 1))
    out = np.where(den > 0, num / den, np.nan)
    return out


def _wcs_for_show(wcs2d, s):
    """Return a FITS header matching the displayed (possibly upsampled) grid."""
    if wcs2d is None:
        return fits.Header()
    hdr = wcs2d.to_header()
    if s > 1:
        for k in ("CDELT1", "CDELT2"):
            if k in hdr:
                hdr[k] = hdr[k] / s
        for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2"):
            if k in hdr:
                hdr[k] = hdr[k] / s
        for k in ("CRPIX1", "CRPIX2"):
            if k in hdr:
                hdr[k] = (hdr[k] - 0.5) * s + 0.5
    return hdr


# -----------------------------------------------------------


def bkg_constant(slice2d, mask, mode="sigclip", clip_sigma=3.0):
    """Return a scalar background level from masked pixels."""
    ok = mask & np.isfinite(slice2d)
    vals = slice2d[ok]
    if vals.size == 0:
        return np.nan
    if mode == "sigclip":
        vals = sigma_clip(vals, sigma=clip_sigma, maxiters=5).compressed()
    return float(np.nanmedian(vals))  # robust default


def bkg_plane(slice2d, mask, clip_sigma=3.0):
    """Fit a plane a*x + b*y + c on masked pixels and return full-size image."""
    ok = mask & np.isfinite(slice2d)
    y, x = np.nonzero(ok)
    if y.size < 10:
        # fall back to constant if too few pixels
        return np.full_like(
            slice2d,
            bkg_constant(slice2d, mask, "sigclip", clip_sigma),
            dtype=float,
        )

    z = slice2d[ok]
    zc = sigma_clip(z, sigma=clip_sigma, maxiters=10)
    keep = ~zc.mask
    if np.count_nonzero(keep) < 10:
        return np.full_like(slice2d, float(np.nanmedian(z)), dtype=float)

    x2, y2, z2 = x[keep], y[keep], z[keep]
    A = np.column_stack([x2, y2, np.ones_like(x2)])
    coeff, *_ = np.linalg.lstsq(A, z2, rcond=None)
    a, b, c = coeff
    ny, nx = slice2d.shape
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny))
    return a * X + b * Y + c


def _mad(a):
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    med = np.nanmedian(a)
    return np.nanmedian(np.abs(a - med))


def choose_plane_if_better(slice2d, mask, clip_sigma=3.0, gain_thresh=0.20):
    """
    Decide between constant vs plane: use plane if it cuts MAD on the masked
    pixels by >= gain_thresh (e.g. 20%).
    """
    ok = mask & np.isfinite(slice2d)
    if np.count_nonzero(ok) < 20:
        return "constant", None

    cst = bkg_constant(slice2d, mask, "sigclip", clip_sigma)
    mad_c = _mad(slice2d[ok] - cst)

    pln = bkg_plane(slice2d, mask, clip_sigma)
    mad_p = _mad((slice2d - pln)[ok])

    if np.isfinite(mad_c) and np.isfinite(mad_p) and (mad_p <= (1 - gain_thresh) * mad_c):
        return "plane", pln
    return "constant", cst


# ------------------------ Cube cache -----------------------
CUBE_CACHE = {}  # idx -> dict(sci, hdr, lam_full)


def get_cube(idx):
    if idx not in CUBE_CACHE:
        path = cubes[idx]["path"]
        with fits.open(path) as hdul:
            sci = hdul["SCI"].data
            hdr = hdul["SCI"].header
        n_wave = int(hdr["NAXIS3"])
        crval3 = float(hdr["CRVAL3"])
        cdelt3 = float(hdr["CDELT3"])
        crpix3 = float(hdr["CRPIX3"])
        lam_full = crval3 + (np.arange(1, n_wave + 1) - crpix3) * cdelt3
        CUBE_CACHE[idx] = dict(sci=sci, hdr=hdr, lam_full=lam_full)

    sci = CUBE_CACHE[idx]["sci"]
    hdr = CUBE_CACHE[idx]["hdr"]
    lam_full = CUBE_CACHE[idx]["lam_full"]

    wcs3d = WCS(hdr)
    wcs2d = wcs3d.celestial

    STATE["lambda_array_full"] = lam_full
    return sci, hdr, wcs3d, wcs2d, lam_full


# -----------------------------------------------------------


# -------------------- Spectrum extraction ------------------
def draw_spectrum(ax, lam, sci, hdr, wcs3d):
    ax.clear()
    _clear_peak_scat()

    ax.set_xlabel("Wavelength (μm)", fontsize="x-small")
    ax.set_ylabel("log$_{10}$ $F_\\lambda$ (MJy)", labelpad=10, fontsize="x-small")
    ax.grid(True, which="both", ls="-", lw=0.25, alpha=1, color="silver")
    ax.tick_params(
        direction="in", top=True, right=True, which="both", width=0.5, length=3
    )
    for axis in ["top", "bottom", "left", "right"]:
        ax.spines[axis].set_linewidth(0.5)

    lam_min, lam_max = channel_configs[STATE["channel"]]["sub_bands"][STATE["sub_band"]]
    ax.set_xlim(lam_min, lam_max)

    mid_lam = 0.5 * (lam[0] + lam[-1])
    sky = STATE["sky_center"]
    world = np.array([[sky.ra.degree, sky.dec.degree, mid_lam]])
    xcen, ycen, _ = wcs3d.wcs_world2pix(world, 0)[0]
    x0, y0 = int(np.round(xcen)), int(np.round(ycen))

    r_pix = STATE["sky_radius_pixel"]
    r_arc = r_pix * STATE["sky_pixel_scale"]

    ax.set_title(
        f"$\\alpha = {sky.to_string('hmsdms').split()[0]} $ \t "
        f"$\\delta = {sky.to_string('hmsdms').split()[1]}$ \t "
        f"$r = {r_arc:.3f}''$",
        fontsize="x-small",
    )

    ny, nx = sci.shape[1], sci.shape[2]
    yy, xx = np.mgrid[0:ny, 0:nx]
    aper = ((xx - x0) ** 2 + (yy - y0) ** 2) <= r_pix**2

    if np.sum(aper) == 0 or x0 < 0 or x0 >= nx or y0 < 0 or y0 >= ny:
        spec_native = np.zeros_like(lam, float)
    else:
        spec_native = np.array(
            [
                np.nanmean(np.where(np.isfinite(sci[i]), sci[i], 0.0)[aper])
                for i in range(sci.shape[0])
            ],
            dtype=float,
        )
        if np.all(np.isnan(spec_native)):
            spec_native = np.zeros_like(lam, float)

    if STATE["index"] != 0:
        spec_native = rf1d(spec_native, lam, channel=int(STATE["channel"]))

    # MJy/sr -> F_lambda (cgs) integrated over aperture area
    sterrad_in_arcsec2 = (180 / np.pi * 3600) ** 2
    area_arcsec2 = np.pi * r_arc**2
    area_sterrad = area_arcsec2 / sterrad_in_arcsec2
    spec_native *= area_sterrad
    # spec_native *= 1e6
    # spec_native = np.divide(spec_native, lam**2) * 3e14 * 1e-23

    STATE["spectrum_array_full"] = spec_native

    lam_in = lam * u.um
    flux_in = spec_native * (u.erg / u.s / u.cm**2 / u.um)
    wave_res = lam[:: STATE["rebin_factor"]]
    target = wave_res * u.um

    resampler = FluxConservingResampler()
    spec1d = Spectrum(spectral_axis=lam_in, flux=flux_in)
    spec1d_r = resampler(spec1d, target)

    lam_rebin = wave_res
    spec_rebin = spec1d_r.flux.to_value(flux_in.unit)

    # continuum (median filter)
    ks = 101
    cont_rebin = medfilt(spec_rebin, kernel_size=ks)
    spec_norm = np.divide(
        spec_rebin,
        cont_rebin,
        out=np.ones_like(spec_rebin),
        where=np.isfinite(cont_rebin) & (cont_rebin > 0),
    )

    # store
    STATE["lambda_array_rebin"] = np.asarray(lam_rebin, float)
    STATE["spectrum_array_rebin"] = np.asarray(spec_rebin, float)
    STATE["continuum_array_rebin"] = np.asarray(cont_rebin, float)
    STATE["spectrum_array_norm"] = np.asarray(spec_norm, float)

    # reanchor current peak if any
    if STATE.get("current_lambda") is not None:
        idx = reanchor_peak(
            prev_mu=STATE["current_lambda"],
            prev_fwhm=STATE.get("line_fit_fwhm"),
            lam_rebin=lam_rebin,
            spec_norm=spec_norm,
        )
        STATE["current_peak"] = idx
    else:
        STATE["current_peak"] = None

    # peaks
    y_for_find = np.where(np.isfinite(spec_norm), spec_norm, 0.0)
    peaks, _ = find_peaks(y_for_find, prominence=STATE["prominence"])
    STATE["peaks_idx"] = peaks if peaks.size else np.array([], dtype=int)

    ax.plot(lam_rebin, np.log10(spec_rebin), c="k", lw=0.75, ls="-")
    ax.plot(lam_rebin, np.log10(cont_rebin), lw=0.75, ls="-", c="red")

    if STATE["peaks_idx"].size:
        STATE["peaks_scat"] = ax.scatter(
            lam_rebin[STATE["peaks_idx"]],
            np.log10(spec_rebin[STATE["peaks_idx"]]),
            marker="d",
            s=16,
            zorder=10,
            facecolor="silver",
            edgecolor="k",
            lw=0.5,
            alpha=0.5,
            picker=True,
            pickradius=5,
        )

    if STATE["current_peak"] is not None:
        i = STATE["current_peak"]
        ax.scatter(
            STATE["lambda_array_rebin"][i],
            np.log10(STATE["spectrum_array_rebin"][i]),
            marker="d",
            s=16,
            zorder=10,
            facecolor="limegreen",
            edgecolor="k",
            lw=0.5,
            alpha=1.0,
        )


# -----------------------------------------------------------


# --------------------- Image drawing -----------------------
cbar = None
ax_img = None
im = None


def draw_image():
    global ax_img, im, cbar

    idx = STATE["index"]
    lam0, lam1, wmin, wmax = current_lambda_limits()
    sci, hdr, wcs3d, wcs2d, lam_full = get_cube(idx)

    STATE["wcs2d"] = wcs2d
    draw_spectrum(ax_spec, lam_full, sci, hdr, wcs3d)

    if STATE["line_fit_center"] is not None and STATE["line_fit_fwhm"] is not None:
        wmin = STATE["line_fit_center"] - STATE["line_fit_fwhm"]
        wmax = STATE["line_fit_center"] + STATE["line_fit_fwhm"]

    mask = (lam_full >= wmin) & (lam_full <= wmax)
    if not np.any(mask):
        raise ValueError(
            f"No channels within {wmin:f}–{wmax:f} μm for {cubes[idx]['label']}"
        )

    image = np.nanmean(sci[mask, :, :], axis=0)
    finite = np.isfinite(image)
    if not np.any(finite):
        raise ValueError("Selected image region has no finite pixels.")

    wave_for_center = 0.5 * (wmin + wmax)
    sky = STATE["sky_center"]
    world = np.array([[sky.ra.degree, sky.dec.degree, wave_for_center]])
    xcen, ycen, _ = wcs3d.wcs_world2pix(world, 0)[0]
    x_center, y_center = int(np.round(xcen)), int(np.round(ycen))
    r_pix = STATE["sky_radius_pixel"]

    if ax_img is not None and ax_img in fig.axes:
        fig.delaxes(ax_img)
    ax_img = fig.add_axes([0.225, 0.1, 0.725, 0.475])

    ax_img.set_xlabel("X (px)", fontsize="x-small")
    ax_img.set_ylabel("Y (px)", fontsize="x-small")
    for spine in ax_img.spines.values():
        spine.set_linewidth(0.5)
    ax_img.tick_params(width=0.5, length=4, labelsize="x-small")

    if (
        STATE.get("line_fit_center") is not None
        and STATE.get("line_fit_fwhm") is not None
    ):
        ax_img.set_title(
            f"$\\lambda_c = {STATE['line_fit_center']:.4f}$ $\\mu$m \t "
            f"FWHM$={STATE['line_fit_fwhm']:.4f}$ $\\mu$m",
            pad=5,
            fontsize="x-small",
        )

    # pre-interpolate on a regular grid (no imshow smoothing)
    s = max(1, int(STATE.get("upsample", 1)))
    img_show = nanzoom(image, s, order=3)

    finite_up = np.isfinite(img_show)
    p_lo, p_hi = STATE["sb_range"]
    p_lo = np.clip(float(p_lo), 0.0, 1.0)
    p_hi = np.clip(float(p_hi), 0.0, 1.0)
    if p_hi < p_lo:
        p_lo, p_hi = p_hi, p_lo
    lo, hi = np.nanpercentile(img_show[finite_up], [p_lo * 100, p_hi * 100])

    mask_out = (~finite_up) | (img_show < lo) | (img_show > hi)
    img_show = img_show.copy()
    img_show[mask_out] = np.nan

    zint = ZScaleInterval(contrast=STATE["z_contrast"])
    vmin, vmax = zint.get_limits(image[np.isfinite(image)])
    norm = ImageNormalize(vmin=vmin, vmax=vmax, stretch=AsinhStretch(a=STATE["asinh_a"]))

    # store displayed arrays + meta
    STATE["current_img_show"] = img_show
    STATE["current_mask_show"] = ~mask_out
    STATE["current_img_native"] = image

    lo_native, hi_native = np.nanpercentile(
        image[np.isfinite(image)], [p_lo * 100, p_hi * 100]
    )
    STATE["current_mask_native"] = (
        np.isfinite(image) & (image >= lo_native) & (image <= hi_native)
    )

    STATE["current_img_meta"] = dict(
        wmin=wmin,
        wmax=wmax,
        plo=float(p_lo),
        phi=float(p_hi),
        vmin=float(vmin),
        vmax=float(vmax),
        upsample=int(s),
        xcen=int(x_center),
        ycen=int(y_center),
        rpix=int(r_pix),
        ch=STATE["channel"],
        sub=STATE["sub_band"],
    )

    cmap = plt.get_cmap(STATE["cmap"]).copy()
    cmap.set_bad("black", 1.0)
    im = ax_img.imshow(
        img_show,
        origin="lower",
        cmap=cmap,
        norm=norm,
        interpolation=STATE["interpolation"],
    )

    ax_img.add_patch(
        Circle(
            (x_center * s, y_center * s),
            r_pix * s,
            ec="white",
            fc="none",
            ls="--",
            lw=0.75,
            alpha=1.0,
        )
    )
    ax_img.plot(
        [x_center * s],
        [y_center * s],
        marker="+",
        ms=5,
        mew=0.75,
        color="white",
        zorder=6,
    )

    if cbar is not None:
        cbar.remove()
    cbar = fig.colorbar(im, ax=ax_img, pad=0.01, aspect=20)
    cbar.set_label(
        "Integrated surface brightness (MJy/sr)",
        fontsize="x-small",
        rotation=-90,
        labelpad=10,
    )
    cbar.ax.tick_params(labelsize="x-small", width=0.5, length=3)
    cbar.outline.set_linewidth(0.5)

    fig.canvas.draw_idle()


# -----------------------------------------------------------


# ---------------------- Line fitting -----------------------
def fit_peak_at(lam0_guess):
    lam_r = STATE["lambda_array_rebin"]
    y_n = STATE["spectrum_array_norm"]
    lam_f = STATE["lambda_array_full"]
    if lam_r is None or y_n is None or lam_f is None or len(lam_r) < 3:
        return False

    lam0 = float(lam0_guess)
    dlam_r = float(np.median(np.diff(lam_r)))
    dlam_f = float(np.median(np.diff(lam_f)))

    for k in (3, 5, 8, 12):
        half = k * dlam_r
        m = (lam_r >= lam0 - half) & (lam_r <= lam0 + half)
        x, f = lam_r[m], y_n[m]
        good = np.isfinite(x) & np.isfinite(f)
        x, f = x[good], f[good]
        if x.size >= 7:
            break
    else:
        return False

    fwhm_min = 1.0 * dlam_r
    fwhm_max = 50.0 * dlam_r
    c0 = 1.0
    amp0 = max(np.nanmax(f) - c0, 1e-3)
    mu0 = x[np.nanargmax(f)]
    fwhm0 = 2.0 * dlam_r

    mod = models.Gaussian1D(
        amplitude=amp0,
        mean=mu0,
        stddev=fwhm0,
        bounds={
            "stddev": (fwhm_min, fwhm_max),
            "amplitude": (0, None),
            "mean": (x.min(), x.max()),
        },
    ) + models.Const1D(amplitude=c0)
    fit = am_fitting.LevMarLSQFitter()(mod, x, f, maxiter=1000)

    mu = float(fit[0].mean.value)
    fwhm = float(fit[0].stddev.value * 2 * np.sqrt(2 * np.log(2)))
    if not (np.isfinite(mu) and np.isfinite(fwhm) and fwhm > 0):
        return False

    half_img = max(1.5 * fwhm, 2.0 * dlam_f)
    wmin, wmax = mu - half_img, mu + half_img
    for _ in range(4):
        mask = (lam_f >= wmin) & (lam_f <= wmax)
        if mask.sum() >= 3:
            break
        half_img *= 2.0
        wmin, wmax = mu - half_img, mu + half_img

    STATE["line_fit_center"] = mu
    STATE["line_fit_fwhm"] = fwhm
    STATE["wave_min"] = wmin
    STATE["wave_max"] = wmax

    if lam_r.size and (lam_r[0] <= mu <= lam_r[-1]):
        STATE["current_peak"] = int(np.argmin(np.abs(lam_r - mu)))
    else:
        STATE["current_peak"] = None
    return True


# -----------------------------------------------------------


# ---------------------- Export helpers ---------------------
def build_basename(kind=None):
    rad = fmt(STATE["sky_radius_pixel"] * STATE["sky_pixel_scale"], 3)
    ra = STATE["sky_center"].to_string("hmsdms").split()[0]
    dec = STATE["sky_center"].to_string("hmsdms").split()[1]
    peak = (
        fmt(STATE.get("line_fit_center"), 4)
        if STATE.get("line_fit_center") is not None
        else "na"
    )
    chan = STATE["channel"]
    sub = STATE["sub_band"]
    instr = channel_configs[chan]["instrument"]
    rebin = STATE["rebin_factor"]

    plo, phi = STATE.get("sb_range", (0.0, 1.0))
    s = int(STATE.get("upsample", 1))
    plo = float(np.clip(plo, 0, 1))
    phi = float(np.clip(phi, 0, 1))
    if phi < plo:
        plo, phi = phi, plo

    basename = f"{instr}_{chan}-{sub}"

    if kind=='cube':
        basename += f"_sb{plo:.2f}-{phi:.2f}"
    elif kind=="image":
        basename += f"_l{peak}_sb{plo:.2f}-{phi:.2f}"
    elif kind=="spec":
        basename += f"_{ra}_{dec}_r{rad}_f{rebin}"

    return basename 


def _write_image_products(base, plotdir):
    # Displayed arrays / meta
    img_show = STATE.get("current_img_show")
    msk_show = STATE.get("current_mask_show")
    img_nat = STATE.get("current_img_native")
    msk_nat = STATE.get("current_mask_native")
    meta = STATE.get("current_img_meta") or {}
    s = int(STATE.get("upsample", 1))

    # Display FITS (upsampled grid) + mask
    if img_show is not None:
        hdr_show = _wcs_for_show(STATE.get("wcs2d"), s)
        for k, v in dict(
            WMIN=meta.get("wmin", np.nan),
            WMAX=meta.get("wmax", np.nan),
            PLO=meta.get("plo", np.nan),
            PHI=meta.get("phi", np.nan),
            VMIN=meta.get("vmin", np.nan),
            VMAX=meta.get("vmax", np.nan),
            UPSCALE=s,
            X0=meta.get("xcen", -1),
            Y0=meta.get("ycen", -1),
            RPIX=meta.get("rpix", -1),
            CH=str(meta.get("ch", "")),
            SUB=str(meta.get("sub", "")),
        ).items():
            try:
                hdr_show[k] = v
            except Exception:
                pass

        # hdu0 = fits.PrimaryHDU(np.asarray(img_show, dtype=np.float32), header=hdr_show)
        # hdul = [hdu0]
        # if msk_show is not None:
        #     hdul.append(
        #         fits.ImageHDU(np.asarray(msk_show, dtype=np.uint8), name="MASK_SHOW")
        #     )
        # fits.HDUList(hdul).writeto(plotdir + f"{base}_display.fits", overwrite=True)
        # print(f"Saved {plotdir}{base}_display.fits")

        # PNG (exact display grid & mask -> NaN)
        fig_i, ax_i = plt.subplots(figsize=(5, 4), dpi=200)
        ax_i.tick_params(length=4, width=0.75, which='both', axis='both', labelsize='small')
        ax_i.set_xlabel('X (px)', fontsize='small')
        ax_i.set_ylabel('Y (px)', fontsize='small')
        
        cmap = plt.get_cmap(STATE["cmap"]).copy()
        cmap.set_bad("black", 1.0)
        im_png = ax_i.imshow(
            img_show,
            origin="lower",
            cmap=cmap,
            interpolation=STATE["interpolation"],
        )
        cbar = fig_i.colorbar(im_png, ax=ax_i, pad=0.01)
        
        cbar.set_label(
        "Integrated surface brightness (MJy/sr)",
        fontsize="x-small",
        rotation=-90,
        labelpad=10,
    )
        cbar.ax.tick_params(labelsize="small", width=0.5, length=3)
        cbar.outline.set_linewidth(0.5)
        
        
        fig_i.savefig(plotdir + f"{base}_image.png", bbox_inches="tight")
        plt.close(fig_i)
        print(f"Saved {plotdir}{base}_image.png")

    # # Native FITS + native mask
    # if img_nat is not None:
    #     hdr_nat = STATE.get("wcs2d").to_header() if STATE.get("wcs2d") else fits.Header()
    #     for k, v in dict(
    #         WMIN=meta.get("wmin", np.nan),
    #         WMAX=meta.get("wmax", np.nan),
    #         PLO=meta.get("plo", np.nan),
    #         PHI=meta.get("phi", np.nan),
    #     ).items():
    #         try:
    #             hdr_nat[k] = v
    #         except Exception:
    #             pass
    #     hdu0 = fits.PrimaryHDU(np.asarray(img_nat, dtype=np.float32), header=hdr_nat)
    #     hdul = [hdu0]
    #     if msk_nat is not None:
    #         hdul.append(
    #             fits.ImageHDU(np.asarray(msk_nat, dtype=np.uint8), name="MASK_NATIVE")
    #         )
    #     fits.HDUList(hdul).writeto(plotdir + f"{base}_native.fits", overwrite=True)
    #     print(f"Saved {plotdir}{base}_native.fits")


def on_export_png(event):
    base = build_basename('spec')
    plotdir = "/Users/ffogantini/Documents/ULX/JWST/combined_analysis/exports/"
    f_spec = plotdir + f"{base}_spec.png"

    lam = STATE.get("lambda_array_rebin")
    spec = STATE.get("spectrum_array_rebin")
    cont = STATE.get("continuum_array_rebin")
    sky = STATE["sky_center"]
    cen = STATE["sky_radius_pixel"] * STATE["sky_pixel_scale"]

    img_nat = STATE.get("current_img_native")
    msk_nat = STATE.get("current_mask_native")

    wmin, wmax = current_lambda_limits()[2], current_lambda_limits()[3]
    if STATE["line_fit_center"] is not None and STATE["line_fit_fwhm"] is not None:
        wmin = STATE["line_fit_center"] - STATE["line_fit_fwhm"]
        wmax = STATE["line_fit_center"] + STATE["line_fit_fwhm"]

        # Export spectrum (png + txt)
        # if lam is not None and spec is not None and cont is not None:
        #     fig_s, ax_s = plt.subplots(1, figsize=plt.figaspect(0.5), dpi=130)
        #     ax_s.tick_params(direction='in', top=True, right=True, length=5, which='both', labelsize='large')
        #     ax_s.plot(lam, spec, lw=1.25, c='k')
        #     ax_s.plot(lam, cont, lw=1.25, linestyle='--', c='r')
        #     ax_s.set_xlabel("Wavelength (μm)", fontsize='large')
        #     ax_s.set_ylabel("$F_\\lambda$ (erg s$^{-1}$ cm$^{-1}$ $\\mu$m$^{-1}$)", fontsize='large')
        #     ax_s.grid(True, ls='-', lw=0.25, c='silver', alpha=1, which='both')
        #     lam_min, lam_max = channel_configs[STATE["channel"]]["sub_bands"][STATE["sub_band"]]
        #     ax_s.set_xlim(lam_min, lam_max)
        #     ax_s.set_yscale('log')
        #     ax_s.axvspan(wmin, wmax, color='green', alpha=0.25)
        #     ax_s.set_title(f"$\\alpha = {sky.to_string('hmsdms').split()[0]} $ \t "
        #                    f"$\\delta = {sky.to_string('hmsdms').split()[1]}$ \t "
        #                    f"$r = {cen:.3f}''$", fontsize='large')
        #     fig_s.savefig(f_spec, bbox_inches="tight")
        #     plt.close(fig_s)

        # with open(plotdir+f'{base}_spec.txt', 'w+') as f:
        #     f.write('# Wavelength (um) \t Flux (erg s-1 cm-2 um-1) \n')
        #     np.savetxt(f, np.c_[lam, spec], fmt='%e \t %e')

    #     print(f"Saved: {f_spec}")
    else:
        print("Spectrum not ready. Skipped spec export.")

    # Export images (display & native)
    base = build_basename('image')
    _write_image_products(base, plotdir)

    # Export background-subtracted cube (per-slice mean over active native pixels)
    base = build_basename('cube')
    _write_background_subtracted_cube(base, plotdir)


def _write_background_subtracted_cube(base, plotdir):
    """Export a cube where, for each wavelength slice in the *current window*,
    the mean SB over the current active native pixels is subtracted."""
    # Fetch cube + wavelength axis
    # idx = STATE["index"]
    # sci, hdr, wcs3d, wcs2d, lam_full = get_cube(idx)

    # # Current wavelength window
    # _, _, wmin, wmax = current_lambda_limits()
    # if STATE.get("line_fit_center") is not None and STATE.get("line_fit_fwhm") is not None:
    #     wmin = STATE["line_fit_center"] - STATE["line_fit_fwhm"]
    #     wmax = STATE["line_fit_center"] + STATE["line_fit_fwhm"]

    # sel = (lam_full >= wmin) & (lam_full <= wmax)
    # if not np.any(sel):
    #     print("No channels in window for background-subtracted cube.")
    #     return

    # # Native active-pixel mask from current sliders (already computed in draw_image)
    # mnat = STATE.get("current_mask_native")
    # if mnat is None:
    #     # Fallback: derive from native collapsed image using current SB mask
    #     image = np.nansum(sci[sel, :, :], axis=0)
    #     finite = np.isfinite(image)
    #     plo, phi = STATE.get("sb_range", (0.0, 1.0))
    #     plo = float(np.clip(plo, 0.0, 1.0)); phi = float(np.clip(phi, 0.0, 1.0))
    #     if phi < plo: plo, phi = phi, plo
    #     lo, hi = np.nanpercentile(image[finite], [plo*100, phi*100])
    #     mnat = np.isfinite(image) & (image >= lo) & (image <= hi)

    # # Build subtracted cube (native grid)
    # sub = np.array(sci[sel, :, :], dtype=float, copy=True)
    # mnat_f = mnat & np.isfinite(mnat)
    # n_active = int(np.sum(mnat_f))
    # for k in range(sub.shape[0]):
    #     sl = sub[k]
    #     # mean SB over active pixels in this slice (finite only)
    #     with np.errstate(invalid='ignore'):
    #         mu = np.nanmean(sl[mnat_f])
    #     if not np.isfinite(mu):
    #         mu = 0.0
    #     sub[k] = sl - mu

    # # Header: adjust spectral WCS for slicing
    # i_idx = np.where(sel)[0]
    # i0 = int(i_idx[0])
    # hdr_out = hdr.copy()
    # hdr_out['NAXIS3'] = sub.shape[0]
    # if 'CRPIX3' in hdr_out:
    #     hdr_out['CRPIX3'] = hdr_out['CRPIX3'] - i0  # align first plane to its true λ
    # # Keep CRVAL3/CDELT3 as-is; add meta
    # meta = STATE.get("current_img_meta") or {}
    # for k, v in dict(
    #     WMIN=float(wmin), WMAX=float(wmax),
    #     PLO=float(meta.get('plo', STATE.get('sb_range',(0,1))[0])),
    #     PHI=float(meta.get('phi', STATE.get('sb_range',(0,1))[1])),
    #     CH=str(STATE["channel"]), SUB=str(STATE["sub_band"]),
    #     BKSUB='MEAN_ACTIVE', BKNPXL=n_active
    # ).items():
    #     try: hdr_out[k] = v
    #     except Exception: pass

    # # Write
    # out = plotdir + f"{base}_subcube.fits"
    # fits.PrimaryHDU(sub.astype(np.float32), header=hdr_out).writeto(out, overwrite=True)
    # print(f"Saved {out}")

    # --- Build full-lambda background-subtracted cube using current SB mask ---
    mask_nat = STATE.get("current_mask_native")
    if mask_nat is not None:
        sci, hdr, wcs3d, wcs2d, lam_full = get_cube(STATE["index"])
        bkg_sub = np.empty_like(sci, dtype=np.float32)

        # Choose per-slice: constant (sigma-clipped) vs plane if it helps
        for i in range(sci.shape[0]):
            sl = sci[i].astype(float)
            mode, model = choose_plane_if_better(
                sl, mask_nat, clip_sigma=3.0, gain_thresh=0.20
            )
            if mode == "plane":
                bkg_img = model
            else:
                level = bkg_constant(sl, mask_nat, mode="sigclip", clip_sigma=3.0)
                bkg_img = np.full_like(sl, level, dtype=float)
            bkg_sub[i] = sl - bkg_img

        out_cube = plotdir + f"{base}_bkgsub_cube.fits"
        h0 = fits.PrimaryHDU(bkg_sub, header=CUBE_CACHE[STATE["index"]]["hdr"])
        h1 = fits.ImageHDU(mask_nat.astype(np.uint8), name="MASK_NATIVE")
        # annotate what we did
        h0.header["BKGMETH"] = (
            "PLANE/CONST",
            "per-slice: plane if MAD improves >=20% else const",
        )
        h0.header["CLIPSIG"] = (3.0, "sigma for sigma-clipped stats")
        fits.HDUList([h0, h1]).writeto(out_cube, overwrite=True)
        print(f"Saved {out_cube}")
    else:
        print("No native SB mask available → skipped background-subtracted cube export.")


# -----------------------------------------------------------


# ----------------------- Event handlers --------------------
def on_pick(event):
    scat = STATE.get("peaks_scat")
    if scat is None or event.artist is not scat:
        return
    if not hasattr(event, "ind") or len(event.ind) == 0:
        return
    if STATE["peaks_idx"] is None or STATE["peaks_idx"].size == 0:
        return
    i_local = int(event.ind[0])
    if i_local < 0 or i_local >= STATE["peaks_idx"].size:
        return
    pk_idx = int(STATE["peaks_idx"][i_local])
    lam0_guess = float(STATE["lambda_array_rebin"][pk_idx])
    STATE["current_lambda"] = lam0_guess
    if fit_peak_at(lam0_guess):
        draw_image()


def on_click(event):
    if (
        (ax_img is None)
        or (event.inaxes is not ax_img)
        or (event.button != MouseButton.LEFT)
    ):
        return
    xpix, ypix = event.xdata, event.ydata
    if xpix is None or ypix is None:
        return
    prev_sky_center = STATE["sky_center"]
    try:
        _, hdr, wcs3d, wcs2d, lam = get_cube(STATE["index"])
        nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])

        s = max(1, int(STATE.get("upsample", 1)))
        x0, y0 = int(np.round(event.xdata / s)), int(np.round(event.ydata / s))
        if not (0 <= x0 < nx and 0 <= y0 < ny):
            print(
                "Warning: Clicked position outside data footprint. Reverting to previous center."
            )
            STATE["sky_center"] = prev_sky_center
            return
        sky = wcs2d.pixel_to_world(x0, y0)
        STATE["sky_center"] = SkyCoord(sky.ra.deg, sky.dec.deg, unit="deg", frame="icrs")
        print(f"({sky.ra.deg}, {sky.dec.deg}, {STATE['sky_radius_pixel']})")
        draw_image()
    except Exception as e:
        print(f"Error processing click: {e}. Reverting to previous center.")
        STATE["sky_center"] = prev_sky_center
        return


def on_radio(label):
    sel = LABEL_TO_INDEX[label]
    if sel == STATE["index"]:
        return
    STATE["index"] = sel
    STATE["channel"] = cubes[sel]["chan"]
    STATE["sub_band"] = cubes[sel]["sub"]
    lam0, lam1 = channel_configs[STATE["channel"]]["sub_bands"][STATE["sub_band"]]
    STATE["lambda_start"], STATE["lambda_end"] = lam0, lam1
    STATE["wave_min"], STATE["wave_max"] = lam0, lam1
    STATE["line_fit_center"] = STATE["line_fit_fwhm"] = None
    STATE["current_lambda"] = STATE["current_peak"] = None
    STATE["sky_pixel_scale"] = channel_configs[STATE["channel"]]["pixel_scale"]

    _clear_peak_scat()
    draw_image()


def on_z(val):
    STATE["z_contrast"] = val
    draw_image()


def on_a(val):
    STATE["asinh_a"] = val
    draw_image()


def on_r(val):
    STATE["sky_radius_pixel"] = int(val)
    draw_image()


def on_p(val):
    STATE["prominence"] = float(val)
    draw_image()


def on_b(val):
    STATE["rebin_factor"] = int(val)
    draw_image()
    if STATE.get("current_lambda") is not None:
        if fit_peak_at(STATE["current_lambda"]):
            STATE["current_lambda"] = STATE["line_fit_center"]
            draw_image()


def on_sb(val):
    STATE["sb_range"] = tuple(s_sb.val)
    draw_image()


_last_export_t = 0.0


def on_export_clicked(event):
    global _last_export_t
    now = time.monotonic()
    if now - _last_export_t < 0.3:
        return
    _last_export_t = now
    on_export_png(None)


def _on_close(evt):
    gc.collect()


# -----------------------------------------------------------


# ---------------------- Matplotlib setup -------------------
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": "x-small",
        "axes.titlesize": "x-small",
        "xtick.labelsize": "x-small",
        "ytick.labelsize": "x-small",
    }
)
fig = plt.figure(figsize=plt.figaspect(0.85), dpi=200)

ax_chk = fig.add_axes([0.03, 0.25, 0.2, 0.4])
ax_spec = fig.add_axes([0.15, 0.7, 0.775, 0.225])

ax_z = fig.add_axes([0.1, 0.06, 0.125, 0.01])
ax_a = fig.add_axes([0.1, 0.03, 0.125, 0.01])
ax_b = fig.add_axes([0.1, 0.09, 0.125, 0.01])
ax_r = fig.add_axes([0.1, 0.12, 0.125, 0.01])
ax_p = fig.add_axes([0.1, 0.15, 0.125, 0.01])

ax_sb = fig.add_axes([0.1, 0.18, 0.125, 0.01])
ax_u = fig.add_axes([0.1, 0.21, 0.125, 0.01])

ax_btn_export = fig.add_axes([0.9, 0.02, 0.09, 0.03])
btn_export = Button(ax_btn_export, "Export data")
btn_export.label.set_size("x-small")

labels = [c["label"] for c in cubes]
radios = RadioButtons(ax_chk, labels=labels, active=STATE["index"], activecolor="blue")
for txt in radios.labels:
    txt.set_fontsize("xx-small")
ax_chk.set_facecolor("none")
for xa in [ax_z, ax_a, ax_r, ax_chk, ax_p, ax_sb, ax_u]:
    for spine in xa.spines.values():
        spine.set_visible(False)

s_z = Slider(
    ax_z,
    "Contrast  ",
    0.1,
    1.0,
    valinit=STATE["z_contrast"],
    valstep=0.1,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_a = Slider(
    ax_a,
    "Scaling  ",
    0.1,
    1.0,
    valinit=STATE["asinh_a"],
    valstep=0.1,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_r = Slider(
    ax_r,
    "Radius [px]  ",
    1,
    10,
    valinit=STATE["sky_radius_pixel"],
    valstep=1,
    valfmt="%d",
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_p = Slider(
    ax_p,
    "Peaks  ",
    0,
    2.0,
    valinit=STATE["prominence"],
    valstep=0.1,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_b = Slider(
    ax_b,
    "Rebin  ",
    1.0,
    10.0,
    valinit=STATE["rebin_factor"],
    valstep=1,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
for s in (s_z, s_a, s_r, s_p, s_b):
    s.label.set_size("x-small")
    s.valtext.set_size("x-small")

s_sb = RangeSlider(
    ax=ax_sb,
    label="SB mask  ",
    valmin=0.0,
    valmax=1.0,
    valinit=STATE["sb_range"],
    valstep=0.05,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_sb.label.set_size("x-small")
s_sb.valtext.set_size("x-small")

s_u = Slider(
    ax_u,
    "Upsample ",
    1,
    5,
    valinit=STATE["upsample"],
    valstep=1,
    handle_style={
        "size": 4,
        "": "o",
        "edgecolor": "k",
        "facecolor": "white",
        "edgewidth": 0.75,
    },
)
s_u.label.set_size("x-small")
s_u.valtext.set_size("x-small")
# -----------------------------------------------------------


# ---------------------- Wire up widgets --------------------
radios.on_clicked(on_radio)
s_z.on_changed(on_z)
s_a.on_changed(on_a)
s_r.on_changed(on_r)
s_p.on_changed(on_p)
s_b.on_changed(on_b)
s_sb.on_changed(on_sb)
s_u.on_changed(lambda v: (STATE.update(upsample=int(v)), draw_image()))
btn_export.on_clicked(on_export_clicked)

fig.canvas.mpl_connect("pick_event", on_pick)
fig.canvas.mpl_connect("button_press_event", on_click)
fig.canvas.mpl_connect("close_event", _on_close)
# -----------------------------------------------------------


# -------------------------- Run ----------------------------
lam0_init, lam1_init = STATE["lambda_start"], STATE["lambda_end"]
STATE["wave_min"], STATE["wave_max"] = lam0_init, lam1_init

fig  # keep figure defined before first draw
ax_img = None  # ensure declared
draw_image()
plt.show()
# -----------------------------------------------------------
