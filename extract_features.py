# extract_features.py
import os, argparse, json, torch
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from dataset.folder_dataset import FolderDataset
from models.dtop import build_dtop
from models.resnet_head import build_resnet
from config import CFG

def load_ckpt(model, ckpt, device):
    if ckpt and os.path.isfile(ckpt):
        sd = torch.load(ckpt, map_location=device)
        model.load_state_dict(sd['state_dict'], strict=True)
    return model

def tolist(x):
    return [float(v) for v in x.detach().cpu().numpy().reshape(-1)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split', default='train')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--do_resnet', action='store_true')
    ap.add_argument('--do_dtop_gap', action='store_true')
    ap.add_argument('--do_dtop_gem', action='store_true')
    ap.add_argument('--ckpt_resnet', default='')
    ap.add_argument('--ckpt_dtop', default='')
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    any_flag = args.do_resnet or args.do_dtop_gap or args.do_dtop_gem
    assert any_flag, "Chọn ít nhất một trong --do_resnet/--do_dtop_gap/--do_dtop_gem"

    cfg = CFG()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    ds = FolderDataset(args.data_root, args.split, img_sizes=cfg.image_sizes, augment=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    resnet = dtop_gap = dtop_gem = None
    if args.do_resnet:
        resnet = build_resnet(cfg.embed_dim).to(device).eval()
        load_ckpt(resnet, args.ckpt_resnet, device)
    if args.do_dtop_gap:
        dtop_gap = build_dtop(cfg.embed_dim, cfg.k_last, local_pool='gap', dpe=cfg.dpe).to(device).eval()
        load_ckpt(dtop_gap, args.ckpt_dtop, device)
    if args.do_dtop_gem:
        dtop_gem = build_dtop(cfg.embed_dim, cfg.k_last, local_pool='gem', dpe=cfg.dpe).to(device).eval()
        load_ckpt(dtop_gem, args.ckpt_dtop, device)

    rows = []
    with torch.no_grad():
        for x, y, paths in tqdm(dl, desc='Extract'):
            x = x.to(device)
            feats = {}
            if resnet is not None: feats['resnet'] = resnet(x)
            if dtop_gap is not None: feats['dtop_gap'] = dtop_gap(x)
            if dtop_gem is not None: feats['dtop_gem'] = dtop_gem(x)

            B = x.size(0)
            for i in range(B):
                row = {'path': paths[i]}
                if 'resnet' in feats: row['resnet_features'] = json.dumps(tolist(feats['resnet'][i]))
                if 'dtop_gap' in feats: row['dtop_features'] = json.dumps(tolist(feats['dtop_gap'][i]))
                if 'dtop_gem' in feats: row['dtop_gem_features'] = json.dumps(tolist(feats['dtop_gem'][i]))
                rows.append(row)

    cols = ['path', 'resnet_features', 'dtop_features', 'dtop_gem_features']
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df.columns: df[c] = None
    df = df[cols]
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved: {args.out_csv} with {len(df)} rows")

if __name__ == '__main__':
    main()
