#!/usr/bin/env python
"""WinCLIP / WinCLIP+ style screener: classify pre-cropped candidate images as normal / defect.

Score = w_text * text_score + w_vis * visual_ref_score  (both in 0..1, higher = more anomalous)

* text_score        zero-shot CLIP: P(anomalous) from compositional normal/anomalous prompt ensembles.
* visual_ref_score  few-shot (WinCLIP+): distance of the crop's CLIP embedding to a memory bank of
                    multi-scale sliding-window crops cut from the FULL-RESOLUTION normal references.
                    Window sizes are derived from the candidate crop sizes, so a reference window and a
                    candidate crop cover similar physical area and are resized to the model input the same way.

Example:
  python winclip_crop_screener.py --ref-dir datasets/carton/normal --crop-dir datasets/crop_image \
      --output-csv screen.csv --object-name "cardboard carton" --save-vis out_vis \
      --calib-dir datasets/crop_normal
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageOps

IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
CACHE_VERSION = 3
MIN_STRIDE = 40  # px; avoids huge banks for very small windows

# ----------------------------------------------------------------------------- prompts
NORMAL_STATES = ['flawless {}', 'perfect {}', 'unblemished {}', 'clean {}', '{} without defect',
                 '{} without damage']
DEFECT_TYPES = ['puncture hole', 'pen mark', 'ink stain', 'scuff', 'abrasion', 'dent']
ANOMALY_STATES = ['damaged {}', '{} with a defect', '{} with damage', 'broken {}', 'stained {}',
                  'scratched {}'] + ['{} with a ' + d for d in DEFECT_TYPES]
TEMPLATES = ['a photo of a {}.', 'a photo of the {}.', 'a close-up photo of a {}.',
             'a cropped photo of the {}.', 'a low resolution photo of a {}.',
             'a photo of a {} for visual inspection.']


# ----------------------------------------------------------------------------- io helpers
def log(*a):
    print(*a, file=sys.stderr, flush=True)


def list_images(root, recursive=True):
    """Return (image paths, skipped non-image paths)."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f'error: not a directory: {root}')
    it = root.rglob('*') if recursive else root.glob('*')
    imgs, skipped = [], []
    for p in sorted(it):
        if p.is_file():
            (imgs if p.suffix.lower() in IMG_EXT else skipped).append(p)
    return imgs, skipped


def load_rgb(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    return img.convert('RGB')


def pick_device(arg):
    if arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if arg.startswith('cuda') and not torch.cuda.is_available():
        log('warning: CUDA not available, falling back to CPU')
        return 'cpu'
    return arg


# ----------------------------------------------------------------------------- model
class Encoder:
    def __init__(self, model_name, pretrained, device):
        import open_clip
        self.device = device
        # Prefer a local weights file in ~/.cache/clip (avoids network); else use the pretrained tag.
        if Path(pretrained).is_file():
            src = pretrained
        else:
            cands = sorted((Path.home() / '.cache' / 'clip').glob(
                f"*{model_name.lower().replace('-', '_')}*{pretrained}*"))
            src = str(cands[0]) if cands else pretrained
        log(f'loading weights: {src}')
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=src)
        self.model = model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        cfg = getattr(self.model.visual, 'preprocess_cfg', {}) or {}
        size = cfg.get('size', getattr(self.model.visual, 'image_size', 224))
        self.size = size if isinstance(size, int) else size[0]
        mean = cfg.get('mean', (0.48145466, 0.4578275, 0.40821073))
        std = cfg.get('std', (0.26862954, 0.26130258, 0.27577711))
        # Same transform for reference windows and candidate crops (square stretch -> model size).
        self.tf = T.Compose([T.Resize((self.size, self.size), interpolation=T.InterpolationMode.BICUBIC),
                             T.ToTensor(), T.Normalize(mean, std)])
        self.pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
        self.use_amp = device.startswith('cuda')
        self.logit_scale = float(self.model.logit_scale.exp()) if hasattr(self.model, 'logit_scale') else 100.0

    @torch.no_grad()
    def encode_pils(self, pils):
        x = torch.stack(list(self.pool.map(self.tf, pils))).to(self.device)
        with torch.autocast(self.device.split(':')[0], enabled=self.use_amp):
            f = self.model.encode_image(x)
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu()

    @torch.no_grad()
    def encode_texts(self, texts):
        tok = self.tokenizer(texts).to(self.device)
        with torch.autocast(self.device.split(':')[0], enabled=self.use_amp):
            f = self.model.encode_text(tok)
        return torch.nn.functional.normalize(f.float(), dim=-1)

    def text_gallery(self, obj):
        def ens(states):
            texts = [t.format(s.format(obj)) for s in states for t in TEMPLATES]
            f = self.encode_texts(texts).mean(0)
            return torch.nn.functional.normalize(f, dim=-1)
        return torch.stack([ens(NORMAL_STATES), ens(ANOMALY_STATES)]).cpu()  # [2, D]: normal, anomaly


# ----------------------------------------------------------------------------- reference bank
def window_shapes_from_crops(crop_paths, n_scales=3):
    """Pick window (w, h) shapes at the 10/50/90th percentile of candidate crop sizes."""
    sizes = []
    for p in crop_paths:
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
        except Exception:
            pass
    if not sizes:
        return [(192, 128)]
    a = np.array(sizes, dtype=float)
    qs = np.linspace(10, 90, n_scales) if n_scales > 1 else [50]
    shapes = []
    for q in qs:
        s = (int(round(np.percentile(a[:, 0], q))), int(round(np.percentile(a[:, 1], q))))
        if s not in shapes:
            shapes.append(s)
    return shapes


def parse_windows(s):
    out = []
    for tok in s.split(','):
        w, h = tok.lower().split('x')
        out.append((int(w), int(h)))
    return out


def cache_key(args, ref_paths, shapes):
    h = hashlib.sha256()
    h.update(json.dumps(dict(v=CACHE_VERSION, model=args.model, pretrained=args.pretrained,
                             shapes=shapes, overlap=args.ref_overlap), sort_keys=True).encode())
    for p in ref_paths:
        st = Path(p).stat()
        h.update(f'{Path(p).resolve()}|{st.st_size}|{int(st.st_mtime)}'.encode())
    return h.hexdigest()[:16]


def build_bank(enc, ref_paths, shapes, overlap, batch_size):
    feats, meta = [], []  # meta: (ref_idx, cx, cy, w, h)
    for ri, rp in enumerate(ref_paths):
        img = load_rgb(rp)
        W, H = img.size
        pils, m = [], []
        for (w, h) in shapes:
            w, h = min(w, W), min(h, H)
            sx, sy = max(MIN_STRIDE, int(w * (1 - overlap))), max(MIN_STRIDE, int(h * (1 - overlap)))
            xs = list(range(0, W - w + 1, sx))
            ys = list(range(0, H - h + 1, sy))
            if xs[-1] != W - w:
                xs.append(W - w)
            if ys[-1] != H - h:
                ys.append(H - h)
            for y in ys:
                for x in xs:
                    pils.append(img.crop((x, y, x + w, y + h)))
                    m.append((ri, x + w / 2, y + h / 2, w, h))
                    if len(pils) == batch_size:
                        feats.append(enc.encode_pils(pils)); meta += m; pils, m = [], []
        if pils:
            feats.append(enc.encode_pils(pils)); meta += m
        log(f'  ref {Path(rp).name}: {W}x{H} -> {sum(1 for t in meta if t[0] == ri)} windows')
    return torch.cat(feats), np.array(meta, dtype=np.float32)


def get_bank(enc, args, ref_paths, shapes):
    cdir = Path(args.cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f'refbank_{cache_key(args, ref_paths, shapes)}.pt'
    if cpath.exists() and not args.no_cache:
        try:
            d = torch.load(cpath, map_location='cpu', weights_only=False)
            log(f'loaded cached reference bank: {cpath.name} ({len(d["feats"])} windows)')
            return d['feats'], d['meta'], d['stats']
        except Exception as e:
            log(f'warning: cache unreadable ({e}); rebuilding')
    log(f'building reference bank from {len(ref_paths)} image(s), window shapes {shapes} ...')
    feats, meta = build_bank(enc, ref_paths, shapes, args.ref_overlap, args.batch_size)
    stats = loo_stats(feats, meta, args.topk)
    torch.save(dict(feats=feats, meta=meta, stats=stats), cpath)
    log(f'saved reference bank cache: {cpath.name}')
    return feats, meta, stats


def nn_distance(q, bank, topk, chunk=2048):
    """1 - mean(top-k cosine similarity) for each row of q."""
    out = []
    for i in range(0, len(q), chunk):
        sim = q[i:i + chunk] @ bank.T
        k = min(topk, sim.shape[1])
        out.append(1 - sim.topk(k, dim=1).values.mean(1))
    return torch.cat(out)


def loo_stats(feats, meta, topk, n_samples=600, seed=0):
    """Leave-one-out nearest-neighbour distance stats of the bank itself (excluding the
    same-image windows that overlap the query), used to normalise the visual score."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(feats), size=min(n_samples, len(feats)), replace=False)
    dev = feats.to('cuda') if torch.cuda.is_available() else feats
    d = []
    for i in idx:
        sim = dev[i:i + 1] @ dev.T
        ri, cx, cy, w, h = meta[i]
        near = (meta[:, 0] == ri) & (np.abs(meta[:, 1] - cx) < w) & (np.abs(meta[:, 2] - cy) < h)
        sim[0, torch.from_numpy(near).to(sim.device)] = -2
        k = min(topk, int((~near).sum()))
        if k == 0:
            continue
        d.append(float(1 - sim.topk(k, dim=1).values.mean()))
    d = np.array(d) if d else np.array([0.1])
    return dict(mean=float(d.mean()), std=float(max(d.std(), 1e-4)), n=len(d))


# ----------------------------------------------------------------------------- scoring
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def score_images(enc, paths, text_gal, bank, stats, args):
    rows, bad = [], []
    for i in range(0, len(paths), args.batch_size):
        chunk, pils, ok = paths[i:i + args.batch_size], [], []
        for p in chunk:
            try:
                pils.append(load_rgb(p)); ok.append(p)
            except Exception as e:
                bad.append((p, str(e)))
        if not pils:
            continue
        f = enc.encode_pils(pils)
        logits = enc.logit_scale * f @ text_gal.T  # [B, 2]
        text = torch.softmax(logits, dim=1)[:, 1].numpy()
        dist = nn_distance(f, bank, args.topk).numpy()
        vis = sigmoid((dist - stats['mean'] - args.vis_offset * stats['std']) / stats['std'])
        for p, t, v, d in zip(ok, text, vis, dist):
            rows.append(dict(path=p, text_score=float(t), visual_ref_score=float(v), nn_distance=float(d)))
    df = pd.DataFrame(rows)
    if len(df):
        wt, wv = args.w_text, args.w_vis
        df['anomaly_score'] = (wt * df.text_score + wv * df.visual_ref_score) / (wt + wv)
    return df, bad


# ----------------------------------------------------------------------------- vis output
def save_vis(df, crop_root, out_dir, thr):
    out = Path(out_dir)
    for sub in ('normal', 'defect'):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for r in df.itertuples():
        rel = Path(r.path).relative_to(crop_root)
        name = '__'.join(rel.with_suffix('').parts) + '.png'
        img = load_rgb(r.path)
        if img.width < 220:  # tiny crops: upscale so the label is readable
            s = 220 / img.width
            img = img.resize((220, max(1, int(img.height * s))), Image.NEAREST)
        strip = 34
        canvas = Image.new('RGB', (img.width, img.height + strip), (0, 0, 0))
        canvas.paste(img, (0, 0))
        d = ImageDraw.Draw(canvas)
        col = (255, 80, 80) if r.prediction == 'defect' else (80, 220, 80)
        d.rectangle([0, 0, img.width - 1, img.height - 1], outline=col, width=3)
        d.text((4, img.height + 2), f'{r.prediction} {r.anomaly_score:.3f} (thr {thr:.3f})', fill=col)
        d.text((4, img.height + 17), f'txt {r.text_score:.2f} vis {r.visual_ref_score:.2f}', fill=(220, 220, 220))
        canvas.save(out / r.prediction / name)


# ----------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ref-dir', required=True, help='folder with 2-3 full-resolution normal images')
    p.add_argument('--crop-dir', required=True, help='folder of candidate crops (searched recursively)')
    p.add_argument('--output-csv', default='screen_results.csv')
    p.add_argument('--object-name', default='cardboard carton')
    p.add_argument('--threshold', type=float, default=0.5, help='anomaly threshold (ignored if --calib-dir)')
    p.add_argument('--device', default='auto', help='auto | cpu | cuda | cuda:N')
    p.add_argument('--save-vis', default=None, help='folder: write annotated crops into normal/ and defect/')
    p.add_argument('--calib-dir', default=None,
                   help='folder of NORMAL validation crops; sets threshold = mean + calib-sigma * std')
    p.add_argument('--calib-sigma', type=float, default=3.0)
    p.add_argument('--model', default='ViT-B-16-plus-240')
    p.add_argument('--pretrained', default='laion400m_e32')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--w-text', type=float, default=0.4)
    p.add_argument('--w-vis', type=float, default=0.6)
    p.add_argument('--topk', type=int, default=1, help='k nearest bank windows averaged for the visual score')
    p.add_argument('--vis-offset', type=float, default=2.0,
                   help='visual score = sigmoid((d-mean-offset*std)/std); 0.5 at mean+offset*std of normal-vs-normal distance')
    p.add_argument('--ref-windows', default=None, help='override reference window sizes, e.g. "128x96,192x128,320x224"')
    p.add_argument('--n-scales', type=int, default=3, help='number of auto window scales from crop-size percentiles')
    p.add_argument('--ref-overlap', type=float, default=0.5, help='window overlap fraction in the reference bank')
    p.add_argument('--cache-dir', default='.winclip_cache')
    p.add_argument('--no-cache', action='store_true')
    return p.parse_args()


def main():
    args = parse_args()
    device = pick_device(args.device)
    ref_paths, ref_skip = list_images(args.ref_dir, recursive=False)
    crop_paths, crop_skip = list_images(args.crop_dir)
    if not ref_paths:
        raise SystemExit(f'error: no reference images in {args.ref_dir}')
    if not crop_paths:
        raise SystemExit(f'error: no candidate images in {args.crop_dir}')
    if len(ref_paths) > 5:
        log(f'note: {len(ref_paths)} reference images found (2-3 expected)')

    size_src = crop_paths
    if args.calib_dir:
        calib_paths, calib_skip = list_images(args.calib_dir)
        size_src = crop_paths + calib_paths
    shapes = parse_windows(args.ref_windows) if args.ref_windows else window_shapes_from_crops(size_src, args.n_scales)

    log(f'device={device} model={args.model}/{args.pretrained}')
    enc = Encoder(args.model, args.pretrained, device)
    text_gal = enc.text_gallery(args.object_name)
    bank, _, stats = get_bank(enc, args, ref_paths, shapes)
    log(f'bank: {len(bank)} windows; normal-vs-normal NN distance mean={stats["mean"]:.4f} std={stats["std"]:.4f}')

    thr = args.threshold
    if args.calib_dir:
        cdf, _ = score_images(enc, calib_paths, text_gal, bank, stats, args)
        if len(cdf):
            thr = float(cdf.anomaly_score.mean() + args.calib_sigma * cdf.anomaly_score.std(ddof=0))
            log(f'calibrated threshold from {len(cdf)} normal crops: {thr:.4f}')
        else:
            log('warning: no usable calibration images; using --threshold')

    df, bad = score_images(enc, crop_paths, text_gal, bank, stats, args)
    if df.empty:
        raise SystemExit('error: no candidate image could be read')
    root = Path(args.crop_dir)
    df['filename'] = [str(Path(p).relative_to(root)).replace('\\', '/') for p in df.path]
    df['prediction'] = np.where(df.anomaly_score >= thr, 'defect', 'normal')
    out = df[['filename', 'anomaly_score', 'text_score', 'visual_ref_score', 'prediction']].round(5)
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)

    if args.save_vis:
        save_vis(df, root, args.save_vis, thr)

    n_def = int((df.prediction == 'defect').sum())
    print('\n==== WinCLIP crop screening summary ====')
    print(f'model            : {args.model} / {args.pretrained} on {device}')
    print(f'reference images : {len(ref_paths)}  (bank windows: {len(bank)}, shapes: {shapes})')
    print(f'crops scored     : {len(df)}   normal: {len(df) - n_def}   defect: {n_def}')
    print(f'threshold        : {thr:.4f}' + ('  (calibrated)' if args.calib_dir else ''))
    print(f'anomaly score    : min {df.anomaly_score.min():.3f}  median {df.anomaly_score.median():.3f}  max {df.anomaly_score.max():.3f}')
    skipped = [str(p) for p in ref_skip + crop_skip] + [f'{p} ({e})' for p, e in bad]
    if skipped:
        print(f'skipped (non-image / unreadable): {len(skipped)}')
        for s in skipped[:10]:
            print('   ', s)
    if 'filename' in df and (df.filename.str.contains('/')).any():
        g = df.assign(src=df.filename.str.split('/').str[0]).groupby('src').prediction.apply(
            lambda s: f'{(s == "defect").sum()}/{len(s)} defect')
        print('per subfolder    :', '; '.join(f'{k}: {v}' for k, v in g.items()))
    print(f'CSV              : {args.output_csv}')
    if args.save_vis:
        print(f'review folders   : {args.save_vis}/normal , {args.save_vis}/defect')


if __name__ == '__main__':
    main()
