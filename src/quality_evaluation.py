"""
quality_evaluation.py  —  Person 3
Phase 3: NIQE (F15), PIQE (F16), MCMA (F17) + 7 Baseline methods
"""
import numpy as np
import cv2
from scipy.ndimage import uniform_filter


# ── F15: NIQE ────────────────────────────────────────────────────────────────
def compute_niqe(image: np.ndarray) -> float:
    img  = image.astype(np.float64)
    mu   = uniform_filter(img, size=7)
    sig  = np.sqrt(np.abs(uniform_filter(img*img, size=7) - mu*mu))
    mscn = (img - mu) / (sig + 1.0)
    ps   = 32
    h, w = mscn.shape
    feats = [[np.mean(mscn[i:i+ps, j:j+ps]), np.var(mscn[i:i+ps, j:j+ps])]
             for i in range(0, h-ps, ps) for j in range(0, w-ps, ps)]
    if not feats:
        feats = [[np.mean(mscn), np.var(mscn)]]
    feats = np.array(feats)
    v1, v2 = np.mean(feats, axis=0), np.array([0.0, 1.0])
    cov1   = np.cov(feats.T) if len(feats) > 1 else np.eye(2)
    cov_avg= (cov1 + np.eye(2)) / 2.0
    try:
        diff = v1 - v2
        return max(float(np.sqrt(diff @ np.linalg.inv(cov_avg) @ diff)), 0.0)
    except np.linalg.LinAlgError:
        return max(float(np.sqrt(np.sum((v1-v2)**2))), 0.0)


# ── F16: PIQE ────────────────────────────────────────────────────────────────
def compute_piqe(image: np.ndarray) -> float:
    C1, bsz = 36.0, 16
    img  = image.astype(np.float64)
    mu   = uniform_filter(img, size=7)
    sig  = np.sqrt(np.abs(uniform_filter(img*img, size=7) - mu*mu))
    mscn = (img - mu) / (sig + 1.0)
    h, w = mscn.shape
    dsk, nsa = 0.0, 0
    for i in range(0, h-bsz, bsz):
        for j in range(0, w-bsz, bsz):
            v = float(np.var(mscn[i:i+bsz, j:j+bsz]))
            if v > 0.1:
                dsk += v; nsa += 1
    return float((dsk + C1) / (nsa + C1)) if nsa > 0 else 100.0


# ── F17: MCMA ────────────────────────────────────────────────────────────────
def compute_mcma(image: np.ndarray) -> float:
    counts, _ = np.histogram(image, bins=256, range=(0, 256))
    total     = float(image.size)
    pdro = float(np.sum(counts > 0)) / 256.0
    ideal = total / 256.0
    phsd  = min(float(np.mean(np.abs(counts - ideal))) / (ideal + 1e-9), 1.0)
    img_f = image.astype(np.float64)
    lv    = uniform_filter(img_f**2, size=5) - uniform_filter(img_f, size=5)**2
    ppu   = float(np.mean(lv < 1.0))
    return float(0.71 * (0.4*pdro - 0.3*phsd - 0.7*ppu + 1.0))


def compute_ssim(ref_img: np.ndarray, img: np.ndarray) -> float:
    from skimage.metrics import structural_similarity as ssim
    gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if len(ref_img.shape) == 3 else ref_img
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    return ssim(gray_ref, gray_img, data_range=255.0)


def evaluate_image_quality(ref_img: np.ndarray, image: np.ndarray) -> dict:
    return {
        'NIQE': compute_niqe(image),
        'PIQE': compute_piqe(image),
        'MCMA': compute_mcma(image),
        'SSIM': compute_ssim(ref_img, image)
    }


# ── Baseline methods ─────────────────────────────────────────────────────────
def apply_he(img):    return cv2.equalizeHist(img)

def apply_esihe(img):
    t = int(np.mean(img))
    l = cv2.equalizeHist(np.where(img<=t, img, t).astype(np.uint8))
    r = cv2.equalizeHist(np.where(img>t,  img, t).astype(np.uint8))
    return np.clip(np.where(img<=t, l.astype(np.float32)*t/255.0,
                   r.astype(np.float32)*(255-t)/255.0+t), 0, 255).astype(np.uint8)

def apply_whe(img, power=0.5):
    c, _ = np.histogram(img.flatten(), bins=256, range=(0,256))
    w = np.power(np.arange(256)/255.0+1e-9, power)
    cdf = np.cumsum(c.astype(np.float64)*w)
    n = (cdf-cdf.min())/(cdf.max()-cdf.min()+1e-9)
    return np.round(n*255).astype(np.uint8)[img]

def apply_agc(img):
    mn = np.mean(img)/255.0+1e-9
    g  = np.clip(np.log(0.5)/(np.log(mn)+1e-9), 0.1, 10.0)
    lut = np.array([int((i/255.0)**g*255) for i in range(256)], dtype=np.uint8)
    return lut[img]

def apply_rdst(img):
    c, _ = np.histogram(img.flatten(), bins=256, range=(0,256))
    cdf  = np.cumsum(c.astype(np.float64)*np.linspace(0.5,1.5,256))
    n    = (cdf-cdf.min())/(cdf.max()-cdf.min()+1e-9)
    return np.round(n*255).astype(np.uint8)[img]

def apply_smbsf(img):
    x = np.arange(256, dtype=np.float64)
    s = 255.0/(1.0+np.exp(-10.0/255.0*(x-float(np.mean(img)))))
    return np.clip(np.round(s),0,255).astype(np.uint8)[img]

def apply_bpgla(img):
    f = img.astype(np.float64)
    g = np.clip(np.log(0.5)/np.log(np.mean(f)/255.0+1e-9), 0.1, 5.0)
    gi = np.power(f/255.0, g)*255.0
    bl = np.clip((gi+np.log1p(gi)/np.log1p(255.0)*255.0)/2.0, 0, 255).astype(np.uint8)
    return cv2.equalizeHist(bl)


BASELINE_METHODS = {
    'HE':    apply_he,
    'ESIHE': apply_esihe,
    'WHE':   apply_whe,
    'AGC':   apply_agc,
    'RDST':  apply_rdst,
    'SMBSF': apply_smbsf,
    'BPGLA': apply_bpgla,
}

def apply_baseline_to_color(bgr, fn):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return cv2.cvtColor(cv2.merge([h, s, fn(v)]), cv2.COLOR_HSV2BGR)









'''
def compute_ssim(ref_img: np.ndarray, img: np.ndarray) -> float:
    """Compute SSIM between ref_img (original gray) and enhanced img. ↑higher better."""
    1. from skimage.metrics import structural_similarity as ssim  # Import SSIM func (scikit-image)
    2. gray_ref = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if len(ref_img.shape) == 3 else ref_img
       # Convert ref to grayscale (if color BGR → gray; else use as-is)
    3. gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
       # Same for enhanced img
    4. return ssim(gray_ref, gray_img, data_range=255.0)
       # Compute SSIM: luminance/contrast/structure similarity (0-1, 1=identical)
'''