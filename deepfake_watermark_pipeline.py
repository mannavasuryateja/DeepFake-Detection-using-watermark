"""
Deepfake Watermark Pipeline
Creates dataset/clean (500), dataset/watermarked (500) and dataset/original copies.
Embeds a grayscale watermark into Y (luma) channel (YCbCr) using additive or multiplicative methods.
Generates per-image PSNR and SSIM metrics and a CSV summary.
Ethical note: Do not use for malicious deepfakes.
"""

import os, sys, argparse, random, csv
from pathlib import Path
from PIL import Image, ImageFilter
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

# Parameters (can be overridden via CLI)
ALPHA = 40.0
BETA = 0.10
WM_SCALE = 0.25
APPLY_BLUR = True
BLUR_RADIUS = 1.0
EMBED_METHOD = 'additive'  # additive | multiply
PSNR_THRESHOLD = 30.0
SSIM_THRESHOLD = 0.90
RANDOM_SEED = 12345
NUM_TOTAL = 1000
NUM_WATERMARK = 500

def makedirs(p):
    Path(p).mkdir(parents=True, exist_ok=True)

def is_image(p):
    return p.suffix.lower() in ['.jpg','.jpeg','.png','.bmp','.tiff']

def load_image_rgb(p):
    return np.array(Image.open(p).convert('RGB'))

def save_image_rgb(arr, p):
    Image.fromarray(np.clip(arr,0,255).astype('uint8')).save(p)

def rgb_to_ycbcr(rgb):
    im = Image.fromarray(rgb.astype('uint8'),'RGB').convert('YCbCr')
    y,cb,cr = im.split()
    return np.array(y).astype(np.float32), np.array(cb).astype(np.float32), np.array(cr).astype(np.float32)

def ycbcr_to_rgb(y,cb,cr):
    y_img = Image.fromarray(np.clip(y,0,255).astype('uint8'))
    cb_img = Image.fromarray(np.clip(cb,0,255).astype('uint8'))
    cr_img = Image.fromarray(np.clip(cr,0,255).astype('uint8'))
    im = Image.merge('YCbCr', (y_img, cb_img, cr_img)).convert('RGB')
    return np.array(im)

def prepare_watermark_mask(wm_path, host_w, host_h, wm_scale=WM_SCALE, apply_blur=APPLY_BLUR):
    wm = Image.open(wm_path).convert('L')
    target_w = max(1, int(host_w * wm_scale))
    ratio = target_w / wm.width
    new_w = max(1, int(wm.width * ratio))
    new_h = max(1, int(wm.height * ratio))
    wm_r = wm.resize((new_w,new_h), Image.BILINEAR)
    if apply_blur:
        wm_r = wm_r.filter(ImageFilter.GaussianBlur(radius=BLUR_RADIUS))
    wm_arr = np.array(wm_r).astype(np.float32) / 255.0
    mask = np.zeros((host_h, host_w), dtype=np.float32)
    x0 = (host_w - new_w)//2; y0 = (host_h - new_h)//2
    mask[y0:y0+new_h, x0:x0+new_w] = wm_arr
    return mask

def embed_additive(Y, mask, alpha=ALPHA):
    return np.clip(Y + alpha * mask, 0, 255)

def embed_multiply(Y, mask, beta=BETA):
    return np.clip(Y * (1.0 + beta * mask), 0, 255)

def compute_metrics(orig, mod):
    psnr = compare_psnr(orig, mod, data_range=255)
    try:
        # Use smaller win_size for small images
        min_dim = min(orig.shape[0], orig.shape[1])
        win_size = min(7, min_dim if min_dim % 2 == 1 else min_dim - 1)
        ssim = compare_ssim(orig, mod, channel_axis=2, data_range=255, win_size=win_size)
    except (TypeError, ValueError):
        ssim = compare_ssim(orig, mod, multichannel=True, data_range=255)
    return float(psnr), float(ssim)

def main(args):
    random.seed(args.seed)
    src = Path(args.src_dir)
    wm = Path(args.watermark)
    out = Path(args.out)
    makedirs(out)
    clean_dir = out / 'clean'; wm_dir = out / 'watermarked'; orig_dir = out / 'original'
    makedirs(clean_dir); makedirs(wm_dir); makedirs(orig_dir)

    imgs = [p for p in src.iterdir() if is_image(p)]
    if len(imgs) < args.num_total:
        raise SystemExit(f'Need at least {args.num_total} images in {src}; found {len(imgs)}')
    picked = random.sample(imgs, args.num_total)
    wm_selected = set(random.sample(picked, args.num_watermark))
    # copy clean
    for p in picked:
        dest = orig_dir / p.name
        if not dest.exists():
            Image.open(p).convert('RGB').save(dest)
    # copy clean subset
    for p in picked:
        if p not in wm_selected:
            Image.open(p).convert('RGB').save(clean_dir / p.name)
    results = []
    for p in wm_selected:
        rgb = load_image_rgb(p)
        h,w = rgb.shape[:2]
        mask = prepare_watermark_mask(wm, w, h, wm_scale=args.wm_scale, apply_blur=args.blur)
        Y,Cb,Cr = rgb_to_ycbcr(rgb)
        if args.method == 'multiply':
            Yp = embed_multiply(Y, mask, beta=args.beta)
        else:
            Yp = embed_additive(Y, mask, alpha=args.alpha)
        rgb_wm = ycbcr_to_rgb(Yp, Cb, Cr)
        save_image_rgb(rgb_wm, wm_dir / p.name)
        psnr, ssim = compute_metrics(rgb, rgb_wm)
        results.append({'filename': p.name, 'psnr': psnr, 'ssim': ssim})
    # write CSV
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(out / 'metrics_per_image.csv', index=False)
    print('Saved dataset to', out)
    print(df.describe())

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir', required=True)
    parser.add_argument('--watermark', required=True)
    parser.add_argument('--out', default='dataset')
    parser.add_argument('--num_total', type=int, default=1000)
    parser.add_argument('--num_watermark', type=int, default=500)
    parser.add_argument('--alpha', type=float, default=40.0)
    parser.add_argument('--beta', type=float, default=0.10)
    parser.add_argument('--wm_scale', type=float, default=0.25)
    parser.add_argument('--method', choices=['additive','multiply'], default='additive')
    parser.add_argument('--blur', action='store_true', default=True)
    parser.add_argument('--seed', type=int, default=12345)
    args = parser.parse_args()
    main(args)
