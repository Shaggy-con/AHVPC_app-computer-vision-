"""
histogram_correction.py  —  Person 1
Phase 1 Steps 1-4: Formulas F1-F6
"""
import numpy as np


def compute_mean_normalized_histogram(image: np.ndarray) -> np.ndarray:
    """F1: hist = h × L (L=255). Mean of hist ≈ 1.0."""
    counts, _ = np.histogram(image.flatten(), bins=256, range=(0, 256))
    return (counts / image.size) * 255.0


def compute_cdf_at_mean(hist: np.ndarray, im_mean: int) -> float:
    """F3: CDF(Im) = Nl / Nt"""
    h  = hist / 255.0
    Nt = np.sum(h)
    return float(np.sum(h[:im_mean + 1]) / Nt) if Nt > 0 else 0.0


def find_optimal_gamma1(hist, im_mean, target_brightness=127, steps=1000):
    """F2,F3: Traverse γ ∈ [0.001,1] to minimise |CDF(Im) − λ|."""
    lam    = target_brightness / 255.0
    gammas = np.linspace(0.001, 1.0, steps)
    deltas, best_g, best_d = [], 0.001, float('inf')
    for g in gammas:
        d = abs(compute_cdf_at_mean(np.power(hist, g), im_mean) - lam)
        deltas.append(d)
        if d < best_d:
            best_d, best_g = d, g
    return float(best_g), list(gammas), deltas


def apply_initial_adjustment(hist, gamma1):
    """F4: hist1(k) = hist(k)^γ₁"""
    return np.power(hist, gamma1)


def apply_detail_protection(hist1, gamma1, alpha=1.0):
    """F5,F6: γ₂=α(1-γ₁), apply γ₂ only to small data (hist1<1)."""
    gamma2 = alpha * (1.0 - gamma1)
    hist2  = hist1.copy()
    mask   = hist1 < 1.0
    hist2[mask] = np.power(hist1[mask], gamma2)
    return hist2, gamma2


def run_phase1_correction(image, target_brightness=127, alpha=1.0, steps=1000):
    """Run Phase 1 Steps 1-4 on a grayscale image."""
    assert image.ndim == 2
    im_mean = int(np.mean(image))
    hist    = compute_mean_normalized_histogram(image)
    gamma1, gv, dv = find_optimal_gamma1(hist, im_mean, target_brightness, steps)
    hist1   = apply_initial_adjustment(hist, gamma1)
    hist2, gamma2 = apply_detail_protection(hist1, gamma1, alpha)
    return dict(hist=hist, hist1=hist1, hist2=hist2,
                gamma1=gamma1, gamma2=gamma2, im_mean=im_mean,
                gamma_values=gv, delta_values=dv)
