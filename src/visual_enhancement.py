"""
visual_enhancement.py  —  Person 2
Phase 1 Steps 5-8 + Phase 2 (Formulas F7-F14)
Colour image support via HSV V-channel.
"""
import numpy as np
import cv2
from histogram_correction import compute_cdf_at_mean, run_phase1_correction


def apply_brightness_control_with_omega(hist2, im_mean, target_brightness=127, sigma=30.0):
    """F7-F11: Compute δ₁/δ₂ and ω together, apply ω-weighted bias → hist3."""
    lam    = target_brightness / 255.0
    omega  = float(np.exp(-((im_mean - target_brightness) ** 2) / (2 * sigma ** 2)))
    cdf_im = compute_cdf_at_mean(hist2, im_mean)
    hist3  = hist2.copy()
    hist_l = np.sum(hist2[:im_mean + 1])
    hist_t = np.sum(hist2)
    lnz    = hist2[:im_mean + 1] > 0
    rnz    = hist2[im_mean + 1:]  > 0
    kl, kr = int(np.sum(lnz)), int(np.sum(rnz))
    if cdf_im <= lam:
        if kl > 0 and (255 - target_brightness) > 0:
            d1 = (target_brightness * hist_t - 255.0 * hist_l) / (kl * (255.0 - target_brightness))
            hist3[:im_mean + 1][lnz] += omega * d1
    else:
        if kr > 0 and target_brightness > 0:
            d2 = (255.0 * hist_l - target_brightness * hist_t) / (kr * target_brightness)
            hist3[im_mean + 1:][rnz] += omega * d2
    return np.clip(hist3, 0, None), omega


def compute_rg_curve() -> np.ndarray:
    """F12: Rg piecewise gray resolution curve (4 segments)."""
    Rg = np.zeros(256)
    for g in range(256):
        if   g < 32:   Rg[g] = -g / 8.0   + 6.0
        elif g < 64:   Rg[g] = -g / 32.0  + 3.0
        elif g < 192:  Rg[g] =  g / 128.0 + 0.5
        else:          Rg[g] =  g / 64.0  - 1.0
    return Rg


def apply_visual_restriction(hist3, rg_slope=2.0, rg_height=5.0):
    """F13,F14: Th = a*Rg+b, hist4 = min(hist3, Th)."""
    Th    = rg_slope * compute_rg_curve() + rg_height
    hist4 = np.minimum(hist3, Th)
    return hist4, Th


def equalize_with_modified_histogram(image, hist):
    """Step 8: CDF-based LUT equalization."""
    norm = hist / (np.sum(hist) + 1e-9)
    cdf  = np.cumsum(norm)
    cdf  = cdf / (cdf[-1] + 1e-9)
    return np.round(cdf * 255).astype(np.uint8)[image]


def run_full_pipeline(image, target_brightness=127, sigma=30.0,
                      alpha=1.0, rg_slope=2.0, rg_height=5.0, steps=1000):
    """All 8 steps on a grayscale image. Returns full results dict."""
    assert image.ndim == 2
    p1             = run_phase1_correction(image, target_brightness, alpha, steps)
    hist3, omega   = apply_brightness_control_with_omega(p1['hist2'], p1['im_mean'], target_brightness, sigma)
    hist4, Th      = apply_visual_restriction(hist3, rg_slope, rg_height)
    img_out        = equalize_with_modified_histogram(image, hist4)
    return dict(
        hist=p1['hist'], hist1=p1['hist1'], hist2=p1['hist2'],
        hist3=hist3, hist4=hist4, Th=Th,
        gamma1=p1['gamma1'], gamma2=p1['gamma2'], omega=omega,
        im_mean=p1['im_mean'],
        gamma_values=p1['gamma_values'], delta_values=p1['delta_values'],
        img_step2=equalize_with_modified_histogram(image, p1['hist1']),
        img_step4=equalize_with_modified_histogram(image, p1['hist2']),
        img_step6=equalize_with_modified_histogram(image, hist3),
        img_out=img_out,
    )


def run_color_pipeline(bgr, target_brightness=127, sigma=30.0,
                       alpha=1.0, rg_slope=2.0, rg_height=5.0, steps=1000):
    """Process colour BGR image: enhance only V channel in HSV space."""
    assert bgr.ndim == 3 and bgr.shape[2] == 3
    hsv              = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = cv2.split(hsv)
    results          = run_full_pipeline(v_ch, target_brightness, sigma, alpha, rg_slope, rg_height, steps)
    hsv_out          = cv2.merge([h_ch, s_ch, results['img_out']])
    return cv2.cvtColor(hsv_out, cv2.COLOR_HSV2BGR), results
