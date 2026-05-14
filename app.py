"""
app.py — Flask Backend for AHEVPC Web Interface
"""
import os, sys, io, base64, time
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, request, jsonify, render_template, send_from_directory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from visual_enhancement  import run_color_pipeline, run_full_pipeline, compute_rg_curve
from quality_evaluation  import evaluate_image_quality, BASELINE_METHODS, apply_baseline_to_color

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024  # 20 MB

UPLOAD_FOLDER  = os.path.join(os.path.dirname(__file__), 'uploads')
RESULTS_FOLDER = os.path.join(os.path.dirname(__file__), 'results')
os.makedirs(UPLOAD_FOLDER,  exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)


# ─── helpers ─────────────────────────────────────────────────────────────────

def img_to_b64(img_bgr: np.ndarray) -> str:
    """Encode a BGR numpy image to base64 PNG string."""
    _, buf = cv2.imencode('.png', img_bgr)
    return base64.b64encode(buf).decode('utf-8')


def gray_to_b64(img_gray: np.ndarray) -> str:
    """Encode a grayscale numpy image to base64 PNG string."""
    _, buf = cv2.imencode('.png', img_gray)
    return base64.b64encode(buf).decode('utf-8')


def make_histogram_plot(hists: dict) -> str:
    """Plot all histograms (hist..hist4 + Th) and return base64 PNG."""
    x = np.arange(256)
    fig, ax = plt.subplots(figsize=(10, 3.5))
    fig.patch.set_facecolor('#0d0d14')
    ax.set_facecolor('#0d0d14')
    palette = {
        'hist' : ('#4dabf7', 1.0, '-'),
        'hist1': ('#ffa94d', 1.0, '-'),
        'hist2': ('#69db7c', 1.0, '-'),
        'hist3': ('#f03e3e', 1.5, '-'),
        'hist4': ('#cc5de8', 2.0, '-'),
        'Th'   : ('#ffffff', 1.2, '--'),
    }
    labels = {
        'hist' : 'hist  (Step1)',
        'hist1': 'hist1 (Step2 γ₁)',
        'hist2': 'hist2 (Step4 detail)',
        'hist3': 'hist3 (Step6 ω-bias)',
        'hist4': 'hist4 (Step7 FINAL)',
        'Th'   : 'Th  (Rg threshold)',
    }
    for key, (col, lw, ls) in palette.items():
        if key in hists:
            ax.plot(x, hists[key], color=col, lw=lw, ls=ls,
                    label=labels[key], alpha=0.9)
    ax.axhline(1.0, color='#adb5bd', ls=':', lw=0.8, label='small/large boundary')
    ax.set_xlabel('Gray level', color='#adb5bd', fontsize=9)
    ax.set_ylabel('hist value',  color='#adb5bd', fontsize=9)
    ax.tick_params(colors='#adb5bd', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2a2a3e')
    legend = ax.legend(fontsize=7.5, loc='upper right',
                       facecolor='#1a1a2e', edgecolor='#2a2a3e',
                       labelcolor='#e9ecef')
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='#0d0d14')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def make_traversal_plot(gamma_values, delta_values, gamma1) -> str:
    """Plot traversal optimisation and return base64 PNG."""
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#0d0d14')
    ax.set_facecolor('#0d0d14')
    ax.plot(gamma_values, delta_values, color='#4dabf7', lw=1.5)
    ax.axvline(gamma1, color='#f03e3e', ls='--', lw=1.5,
               label=f'γ₁ = {gamma1:.3f}')
    ax.set_xlabel('γ', color='#adb5bd', fontsize=9)
    ax.set_ylabel('|CDF(Im) − λ|', color='#adb5bd', fontsize=9)
    ax.tick_params(colors='#adb5bd', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2a2a3e')
    ax.legend(fontsize=8, facecolor='#1a1a2e', edgecolor='#2a2a3e',
              labelcolor='#e9ecef')
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='#0d0d14')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def make_rg_plot(Th) -> str:
    """Plot Rg curve and threshold and return base64 PNG."""
    x  = np.arange(256)
    Rg = compute_rg_curve()
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor('#0d0d14')
    ax.set_facecolor('#0d0d14')
    ax.plot(x, Rg, color='#4dabf7', lw=1.5, label='Rg curve (F12)')
    ax.plot(x, Th, color='#f03e3e', lw=1.5, ls='--', label='Th = 2·Rg+5 (F13)')
    ax.set_xlabel('Gray level', color='#adb5bd', fontsize=9)
    ax.set_ylabel('Threshold',  color='#adb5bd', fontsize=9)
    ax.tick_params(colors='#adb5bd', labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor('#2a2a3e')
    ax.legend(fontsize=8, facecolor='#1a1a2e', edgecolor='#2a2a3e',
              labelcolor='#e9ecef')
    plt.tight_layout(pad=0.5)
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=130, bbox_inches='tight',
                facecolor='#0d0d14')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')


# ─── routes ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/enhance', methods=['POST'])
def enhance():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Empty filename'}), 400

    # Read parameters
    It        = int(request.form.get('It', 127))
    sigma     = float(request.form.get('sigma', 30))
    alpha     = float(request.form.get('alpha', 1.0))
    rg_slope  = float(request.form.get('a', 2.0))
    rg_height = float(request.form.get('b', 5.0))

    # Decode image
    file_bytes = np.frombuffer(file.read(), np.uint8)
    bgr        = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if bgr is None:
        return jsonify({'error': 'Could not decode image'}), 400

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    is_color = True

    # ── Run AHEVPC ────────────────────────────────────────────
    t0 = time.time()
    enhanced_color, results = run_color_pipeline(
        bgr, target_brightness=It, sigma=sigma,
        alpha=alpha, rg_slope=rg_slope, rg_height=rg_height
    )
    proc_ms = (time.time() - t0) * 1000

    # ── Run all baselines ──────────────────────────────────────
    baseline_results = {}
    baseline_metrics = {}
    for bname, bfn in BASELINE_METHODS.items():
        bl_color = apply_baseline_to_color(bgr, bfn)
        bl_gray  = bfn(gray)
        baseline_results[bname] = img_to_b64(bl_color)
        baseline_metrics[bname] = evaluate_image_quality(gray, bl_gray)

# ── Metrics ────────────────────────────────────────────────
    orig_metrics   = evaluate_image_quality(gray, gray)
    ahevpc_metrics = evaluate_image_quality(gray, results['img_out'])
    rel_err        = abs(np.mean(results['img_out']) - It) / It

    # ── Plots ──────────────────────────────────────────────────
    hist_plot = make_histogram_plot({
        'hist' : results['hist'],
        'hist1': results['hist1'],
        'hist2': results['hist2'],
        'hist3': results['hist3'],
        'hist4': results['hist4'],
        'Th'   : results['Th'],
    })
    traversal_plot = make_traversal_plot(
        results['gamma_values'], results['delta_values'], results['gamma1']
    )
    rg_plot = make_rg_plot(results['Th'])

    # ── Step images (grayscale → displayed as-is) ──────────────
    step_images = {
        'original' : img_to_b64(bgr),
        'step2'    : gray_to_b64(results['img_step2']),
        'step4'    : gray_to_b64(results['img_step4']),
        'step6'    : gray_to_b64(results['img_step6']),
        'final'    : img_to_b64(enhanced_color),
    }

    return jsonify({
        'original'        : img_to_b64(bgr),
        'enhanced'        : img_to_b64(enhanced_color),
        'step_images'     : step_images,
        'baselines'       : baseline_results,
        'baseline_metrics': baseline_metrics,
        'orig_metrics'    : orig_metrics,
        'ahevpc_metrics'  : ahevpc_metrics,
        'params'          : {
            'gamma1'   : round(results['gamma1'], 4),
            'gamma2'   : round(results['gamma2'], 4),
            'omega'    : round(results['omega'],  4),
            'im_mean'  : results['im_mean'],
            'out_mean' : round(float(np.mean(results['img_out'])), 2),
            'rel_error': round(rel_err, 4),
            'proc_ms'  : round(proc_ms, 1),
        },
        'plots': {
            'histogram' : hist_plot,
            'traversal' : traversal_plot,
            'rg_curve'  : rg_plot,
        }
    })


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
