#!/usr/bin/env python3
"""
EDA & Balancing utilities for class-folder image datasets (LeafSnap/MalayaKew style).

Usage examples
--------------
# 1) EDA trên train/val/test, lưu chart & CSV:
python tools/eda_and_balance.py eda \
  --data_root /path/to/leafsnap \
  --splits train val test \
  --out_dir outputs/eda

# 2) Cân bằng split train (downsample & augment on-disk):
python tools/eda_and_balance.py balance \
  --data_root /path/to/leafsnap \
  --split train \
  --dst_root /path/to/leafsnap_balanced \
  --max_per_class 200 \
  --min_per_class 50 \
  --seed 42
"""

import os, sys, glob, random, argparse
from PIL import Image
import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _compute_bins(series, bins, mode):
    """
    series: pandas Series (float/int)
    bins:   int khi mode='fixed' (ví dụ 100)
    mode:   one of {'fixed','auto','fd','scott','sturges','sqrt'}
    """
    x = series.dropna().to_numpy()
    if x.size == 0:
        return 10
    if mode == 'fixed':
        return int(bins)
    # dùng numpy để lấy bin edges theo rule, rồi trả edges
    return np.histogram_bin_edges(x, bins=mode)

try:
    from torchvision import transforms as T
    from torchvision.transforms import functional as TF
except Exception:
    T = None
    TF = None

IMG_EXTS = ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')

# ----------------------------- helpers -----------------------------

def is_image(p): return p.lower().endswith(IMG_EXTS)
def ensure_dir(p): os.makedirs(p, exist_ok=True)

def dhash(image, hash_size=8):
    """Simple difference hash for near-duplicate detection (no extra deps)."""
    img = image.convert('L').resize((hash_size+1, hash_size), Image.Resampling.LANCZOS)
    diff = []
    for r in range(hash_size):
        for c in range(hash_size):
            diff.append(img.getpixel((c, r)) < img.getpixel((c+1, r)))
    value = 0
    for i,v in enumerate(diff):
        if v: value |= 1 << i
    return f"{value:0{hash_size*hash_size//4}x}"

def safe_open_image(path):
    try:
        with Image.open(path) as im:
            im.load()
            return im.copy(), None
    except Exception as e:
        return None, str(e)

def gini_coefficient(counts):
    if len(counts)==0: return 0.0
    arr = np.sort(np.asarray(counts, dtype=float))
    n = arr.size
    if n==0: return 0.0
    cum = np.cumsum(arr)
    gini = (n + 1 - 2 * np.sum(cum) / cum[-1]) / n
    return float(gini)

def entropy(p, eps=1e-12):
    p = p / (p.sum() + eps)
    return float(-(p * np.log2(p + eps)).sum())

def js_divergence(p, q, eps=1e-12):
    p = p / (p.sum() + eps); q = q / (q.sum() + eps)
    m = 0.5*(p+q)
    def kl(a,b): return np.sum(a*(np.log2(a+eps)-np.log2(b+eps)))
    return float(0.5*kl(p,m) + 0.5*kl(q,m))

# ----------------------------- EDA -----------------------------

def scan_split(data_root, split):
    root = os.path.join(data_root, split)
    assert os.path.isdir(root), f"Split not found: {root}"
    classes = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])
    rows = []
    for cls in tqdm(classes, desc=f"Scan {split}"):
        cdir = os.path.join(root, cls)
        for p in glob.glob(os.path.join(cdir, '*')):
            if not is_image(p): continue
            size_bytes = os.path.getsize(p)
            im, err = safe_open_image(p)
            if im is None:
                rows.append(dict(split=split, cls=cls, path=p, ok=False, err=err,
                                 w=None, h=None, aspect=None, bytes=size_bytes, dhash=None))
                continue
            w,h = im.size
            aspect = round(w/h, 6) if h else None
            rows.append(dict(split=split, cls=cls, path=p, ok=True, err=None,
                             w=w, h=h, aspect=aspect, bytes=size_bytes, dhash=dhash(im)))
    return pd.DataFrame(rows)


def eda_charts(df, out_dir, split, bins_w=100, bins_h=100, bins_ratio=120, bins_mode='fixed'):
    ensure_dir(out_dir)
    df.to_csv(os.path.join(out_dir, f"{split}_metadata.csv"), index=False)

    # class counts
    cnt = df.groupby('cls').size().sort_values(ascending=False)
    cnt.to_csv(os.path.join(out_dir, f"{split}_class_counts.csv"))
    plt.figure()
    cnt.plot(kind='bar', title=f"{split}: class counts")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{split}_class_counts.png"))
    plt.close()

    good = df[df['ok'] == True]
    if len(good) > 0:
        # width hist
        plt.figure()
        bw = _compute_bins(good['w'], bins_w, bins_mode)
        plt.hist(good['w'].dropna().to_numpy(), bins=bw)
        plt.title(f"{split}: width distribution (bins={bins_mode if bins_mode!='fixed' else bins_w})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{split}_width_hist.png"))
        plt.close()

        # height hist
        plt.figure()
        bh = _compute_bins(good['h'], bins_h, bins_mode)
        plt.hist(good['h'].dropna().to_numpy(), bins=bh)
        plt.title(f"{split}: height distribution (bins={bins_mode if bins_mode!='fixed' else bins_h})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{split}_height_hist.png"))
        plt.close()

        # aspect ratio hist
        plt.figure()
        br = _compute_bins(good['aspect'], bins_ratio, bins_mode)
        plt.hist(good['aspect'].dropna().to_numpy(), bins=br)
        plt.title(f"{split}: aspect ratio w/h (bins={bins_mode if bins_mode!='fixed' else bins_ratio})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{split}_aspect_hist.png"))
        plt.close()
    
    # corrupted & near-duplicates
    bad = df[df['ok']==False]
    if len(bad)>0: bad.to_csv(os.path.join(out_dir, f"{split}_corrupted.csv"), index=False)
    if 'dhash' in df.columns:
        dup = df.groupby('dhash').filter(lambda g: len(g)>1).sort_values('dhash')
        if len(dup)>0: dup.to_csv(os.path.join(out_dir, f"{split}_near_duplicates.csv"), index=False)

    # imbalance metrics
    counts = cnt.values.astype(float)
    summ = dict(
        split=split, num_images=int(df['ok'].sum()), num_corrupted=int((df['ok']==False).sum()),
        num_classes=int(df['cls'].nunique()),
        min_per_class=int(counts.min()) if len(counts) else 0,
        max_per_class=int(counts.max()) if len(counts) else 0,
        median_per_class=float(np.median(counts)) if len(counts) else 0.0,
        gini=float(gini_coefficient(counts)),
        entropy=float(entropy(counts)),
        imbalance_ratio=float((counts.max()/(counts.min()+1e-12))) if len(counts) else 0.0
    )
    pd.Series(summ).to_json(os.path.join(out_dir, f"{split}_summary.json"), indent=2)

def compare_splits(out_dir, split_dfs):
    splits = list(split_dfs.keys())
    classes = sorted(set().union(*[set(df['cls']) for df in split_dfs.values()]))
    mats = {}
    for sp, df in split_dfs.items():
        counts = df.groupby('cls').size()
        vec = np.array([counts.get(c,0) for c in classes], dtype=float)
        mats[sp] = vec
    rows = []
    for i in range(len(splits)):
        for j in range(i+1, len(splits)):
            a,b = splits[i], splits[j]
            rows.append(dict(split_a=a, split_b=b, JS_divergence=js_divergence(mats[a], mats[b])))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "split_js_divergence.csv"), index=False)

def run_eda(args):
    out_root = args.out_dir
    os.makedirs(out_root, exist_ok=True)
    dfs = {}
    for sp in args.splits:
        df = scan_split(args.data_root, sp); dfs[sp] = df
        eda_charts(
            df, os.path.join(out_root, sp), sp,
            bins_w=args.hist_bins_w,
            bins_h=args.hist_bins_h,
            bins_ratio=args.hist_bins_ratio,
            bins_mode=args.hist_bins_mode
        )
    if len(dfs)>=2: compare_splits(out_root, dfs)

# ----------------------------- Balancing -----------------------------

def make_aug_pipeline():
    """Return a callable(img)->img for on-disk augmentation."""
    if TF is not None:
        def aug(im):
            if random.random()<0.5: im = TF.hflip(im)
            angle = random.uniform(-20,20); im = TF.rotate(im, angle, interpolation=TF.InterpolationMode.BILINEAR)
            tx = random.uniform(-0.05,0.05); ty = random.uniform(-0.05,0.05)
            scale = random.uniform(0.9,1.1); shear = random.uniform(-10,10)
            im = TF.affine(im, angle=0, translate=(int(tx*im.width), int(ty*im.height)),
                           scale=scale, shear=shear, interpolation=TF.InterpolationMode.BILINEAR)
            if T is not None and random.random()<0.8:
                im = T.ColorJitter(0.15,0.15,0.15,0.05)(im)
            return im
        return aug
    else:
        def aug_basic(im):
            if random.random()<0.5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
            im = im.rotate(random.uniform(-15,15))
            return im
        return aug_basic

def balance_split(data_root, split, dst_root, max_per_class, min_per_class, seed=42):
    """
    - Downsample nếu #mẫu > max_per_class.
    - Augment nếu #mẫu < min_per_class (tạo ảnh mới _augXXXX).
    """
    random.seed(seed)
    src = os.path.join(data_root, split)
    dst = os.path.join(dst_root, split)
    assert os.path.isdir(src), f"Split not found: {src}"
    os.makedirs(dst, exist_ok=True)
    classes = sorted([d for d in os.listdir(src) if os.path.isdir(os.path.join(src, d))])
    aug_fn = make_aug_pipeline()

    rows = []
    for cls in tqdm(classes, desc=f"Balance {split}"):
        scls = os.path.join(src, cls); dcls = os.path.join(dst, cls); os.makedirs(dcls, exist_ok=True)
        imgs = [p for p in glob.glob(os.path.join(scls,'*')) if is_image(p)]
        n = len(imgs); before = n

        # Downsample
        if n > max_per_class:
            keep = sorted(random.sample(imgs, max_per_class))
        else:
            keep = sorted(imgs)

        # Copy keep
        for p in keep:
            outp = os.path.join(dcls, os.path.basename(p))
            if os.path.abspath(p) != os.path.abspath(outp):
                with open(p, 'rb') as fi, open(outp, 'wb') as fo:
                    fo.write(fi.read())

        # Augment to reach min_per_class
        need = max(0, min_per_class - len(keep))
        if need>0:
            idx=0
            for k in range(need):
                src_p = keep[idx % len(keep)] if keep else imgs[idx % n]; idx+=1
                with Image.open(src_p) as im:
                    im = im.convert('RGB')
                    im_aug = aug_fn(im)
                    name, ext = os.path.splitext(os.path.basename(src_p))
                    outp = os.path.join(dcls, f"{name}_aug{k:04d}{ext or '.jpg'}")
                    im_aug.save(outp, quality=95)

        after = len([p for p in glob.glob(os.path.join(dcls,'*')) if is_image(p)])
        rows.append(dict(split=split, cls=cls, before=before, after=after))

    # Report
    rep = pd.DataFrame(rows)
    rep_dir = os.path.join(dst_root, 'reports'); os.makedirs(rep_dir, exist_ok=True)
    rep.to_csv(os.path.join(rep_dir, f"{split}_balance_report.csv"), index=False)

    plt.figure()
    rep.set_index('cls')['after'].sort_values(ascending=False).plot(kind='bar', title=f"{split}: class counts after balancing")
    plt.tight_layout(); plt.savefig(os.path.join(rep_dir, f"{split}_counts_after.png")); plt.close()

def run_balance(args):
    balance_split(args.data_root, args.split, args.dst_root, args.max_per_class, args.min_per_class, args.seed)

# ----------------------------- CLI -----------------------------

def build_parser():
    ap = argparse.ArgumentParser(description="EDA & Balancing for class-folder image datasets")
    sub = ap.add_subparsers(dest='cmd', required=True)

    eda = sub.add_parser('eda', help='Run EDA and save charts/CSVs')
    eda.add_argument('--data_root', required=True)
    eda.add_argument('--splits', nargs='+', default=['train'])
    eda.add_argument('--out_dir', default='outputs/eda')
    eda.add_argument('--hist_bins_w', type=int, default=100)
    eda.add_argument('--hist_bins_h', type=int, default=100)
    eda.add_argument('--hist_bins_ratio', type=int, default=120)
    eda.add_argument('--hist_bins_mode', choices=['fixed','auto','fd','scott','sturges','sqrt'], default='fixed')
    eda.set_defaults(func=run_eda)

    bal = sub.add_parser('balance', help='Balance a split via downsampling+augmentation')
    bal.add_argument('--data_root', required=True)
    bal.add_argument('--split', default='train')
    bal.add_argument('--dst_root', required=True)
    bal.add_argument('--max_per_class', type=int, required=True)
    bal.add_argument('--min_per_class', type=int, required=True)
    bal.add_argument('--seed', type=int, default=42)
    bal.set_defaults(func=run_balance)

    return ap

def main():
    ap = build_parser()
    args = ap.parse_args()
    args.func(args)

if __name__ == '__main__':
    main()
