import os, argparse, torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CFG
from dataset.folder_dataset import FolderDataset
from models.dtop import build_dtop
from models.resnet_head import build_resnet
from losses.triplet import BatchHardTriplet
from losses.proxy_anchor import ProxyAnchorLoss


def build_optimizer(modules, lr=2e-4, weight_decay=1e-4):
    """
    modules: 1 module hoặc list/tuple các module (vd. model + criterion)
    - Bỏ weight_decay cho 'norm'/'bn'/'bias'
    """
    import torch.optim as optim
    if not isinstance(modules, (list, tuple)):
        modules = [modules]

    params = []
    for m in modules:
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            wd = 0.0 if ('norm' in n.lower() or 'bn' in n.lower() or 'bias' in n.lower()) else weight_decay
            params.append({'params': p, 'weight_decay': wd})

    return optim.AdamW(params, lr=lr, betas=(0.9, 0.999))


def save_ckpt(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({'state_dict': model.state_dict()}, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--model', choices=['dtop', 'resnet'], default='dtop')
    ap.add_argument('--loss', choices=['triplet', 'proxyanchor'], default='triplet')
    ap.add_argument('--local_pool', choices=['gap', 'gem'], default='gap')
    ap.add_argument('--multi_sizes', type=int, nargs='+', default=[192, 224, 256, 288])
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    cfg = CFG()
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    pin_mem = (device.type == 'cuda')

    # Datasets / Loaders
    train_set = FolderDataset(args.data_root, 'train', img_sizes=tuple(args.multi_sizes), augment=True)
    val_set   = FolderDataset(args.data_root, 'val',   img_sizes=tuple(args.multi_sizes), augment=False)
    num_classes = len(train_set.class_to_idx)

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin_mem, drop_last=False
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin_mem, drop_last=False
    )

    # Model
    if args.model == 'dtop':
        model = build_dtop(cfg.embed_dim, cfg.k_last, local_pool=args.local_pool, dpe=cfg.dpe)
    else:
        model = build_resnet(cfg.embed_dim)
    model.to(device)

    # Loss
    if args.loss == 'triplet':
        criterion = BatchHardTriplet(margin=cfg.margin)
        criterion.to(device)
        optimizer = build_optimizer(model, lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        # Proxy-Anchor: proxies là tham số học -> đưa loss lên device và tối ưu luôn
        criterion = ProxyAnchorLoss(num_classes=num_classes, feat_dim=cfg.embed_dim, alpha=24.0, margin=0.05)
        criterion.to(device)
        optimizer = build_optimizer([model, criterion], lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_metric = float('inf')
    save_dir = os.path.join(cfg.save_dir, f"{args.model}_{args.loss}_{args.local_pool}")
    os.makedirs(save_dir, exist_ok=True)

    # Kiểm tra val rỗng để tránh ZeroDivisionError
    val_count = len(val_set) if hasattr(val_set, '__len__') else 0
    do_val = val_count > 0
    if not do_val:
        print("[WARN] Validation set is empty -> skip validation each epoch.")

    for epoch in range(1, cfg.epochs + 1):
        # -------------------- Train --------------------
        model.train()
        total = 0.0
        n_samples = 0

        pbar = tqdm(train_loader, desc=f'Train {epoch}/{cfg.epochs}')
        for x, y, _ in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            e = model(x)
            loss = criterion(e, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = x.size(0)
            total += loss.item() * bs
            n_samples += bs
            pbar.set_postfix(loss=total / max(1, n_samples))

        tr = total / max(1, n_samples)

        # -------------------- Validate --------------------
        if do_val:
            model.eval()
            vtot = 0.0
            with torch.no_grad():
                for x, y, _ in val_loader:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    e = model(x)
                    loss = criterion(e, y)
                    vtot += loss.item() * x.size(0)
            va = vtot / max(1, val_count)
            print({'train_loss': tr, 'val_loss': va})
            current_metric = va
        else:
            print({'train_loss': tr, 'val_loss': None})
            current_metric = tr  # dùng train loss để chọn best khi không có val

        # -------------------- Save --------------------
        if current_metric < best_metric:
            best_metric = current_metric
            save_ckpt(model, os.path.join(save_dir, 'best.pt'))

    save_ckpt(model, os.path.join(save_dir, 'last.pt'))


if __name__ == '__main__':
    main()
