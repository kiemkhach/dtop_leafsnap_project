# tools/split_dataset.py
import os, glob, argparse, shutil, random

IMG_EXTS = ('.png','.jpg','.jpeg','.bmp','.tif','.tiff')

def list_classes(dirpath):
    return sorted([d for d in os.listdir(dirpath) if os.path.isdir(os.path.join(dirpath, d))])

def list_images(dirpath):
    return sorted([p for p in glob.glob(os.path.join(dirpath, '*')) if p.lower().endswith(IMG_EXTS)])

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def split_from_all(src, dst, val_ratio, test_ratio, seed=42, move=False):
    random.seed(seed)
    ensure_dir(dst)
    train_dir = os.path.join(dst, 'train')
    val_dir   = os.path.join(dst, 'val')
    test_dir  = os.path.join(dst, 'test')
    for d in [train_dir, val_dir, test_dir]: ensure_dir(d)
    for cls in list_classes(src):
        imgs = list_images(os.path.join(src, cls))
        random.shuffle(imgs)
        n = len(imgs)
        n_test = max(1, int(n*test_ratio))
        n_val  = max(1, int(n*val_ratio))
        test_imgs = imgs[:n_test]
        val_imgs  = imgs[n_test:n_test+n_val]
        train_imgs= imgs[n_test+n_val:]
        for split, arr in [('train', train_imgs),('val', val_imgs),('test', test_imgs)]:
            dst_cls = os.path.join(dst, split, cls); ensure_dir(dst_cls)
            for p in arr:
                dstp = os.path.join(dst_cls, os.path.basename(p))
                if move: shutil.move(p, dstp)
                else: shutil.copy2(p, dstp)

def split_val_from_train(dst, val_ratio, seed=42, move=False):
    random.seed(seed)
    train_dir = os.path.join(dst, 'train')
    val_dir   = os.path.join(dst, 'val'); ensure_dir(val_dir)
    for cls in list_classes(train_dir):
        src_cls = os.path.join(train_dir, cls)
        imgs = list_images(src_cls); random.shuffle(imgs)
        n_val = max(1, int(len(imgs)*val_ratio))
        for p in imgs[:n_val]:
            dstp = os.path.join(val_dir, cls); ensure_dir(dstp)
            if move: shutil.move(p, os.path.join(dstp, os.path.basename(p)))
            else: shutil.copy2(p, os.path.join(dstp, os.path.basename(p)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True, help='Thư mục gốc chứa <class>/* hoặc dataset có sẵn train/test')
    ap.add_argument('--dst', required=True, help='Thư mục output chứa train/val/test')
    ap.add_argument('--val_ratio', type=float, default=0.2)
    ap.add_argument('--test_ratio', type=float, default=0.2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--move', action='store_true', help='Di chuyển thay vì copy')
    args = ap.parse_args()

    if os.path.isdir(os.path.join(args.src, 'train')):
        os.makedirs(args.dst, exist_ok=True)
        if os.path.isdir(os.path.join(args.src,'train')):
            shutil.copytree(os.path.join(args.src,'train'), os.path.join(args.dst,'train'), dirs_exist_ok=True)
        if os.path.isdir(os.path.join(args.src,'test')):
            shutil.copytree(os.path.join(args.src,'test'), os.path.join(args.dst,'test'), dirs_exist_ok=True)
        split_val_from_train(args.dst, args.val_ratio, args.seed, args.move)
    else:
        split_from_all(args.src, args.dst, args.val_ratio, args.test_ratio, args.seed, args.move)

if __name__ == '__main__':
    main()
