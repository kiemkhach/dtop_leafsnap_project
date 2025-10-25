
import os, argparse, torch, numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import CFG
from dataset.folder_dataset import FolderDataset
from models.dtop import build_dtop
from models.resnet_head import build_resnet

def load_ckpt(model, path, map_location='cpu'):
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt['state_dict'], strict=True)
    return model

def recall_at_k(emb, labels, ks=(1,5,10)):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    S = emb @ emb.T
    np.fill_diagonal(S, -np.inf)
    res = {}
    for k in ks:
        idx = np.argpartition(-S, kth=k, axis=1)[:, :k]
        hit = np.any(labels[idx]==labels[:,None], axis=1)
        res[f'R@{k}'] = float(hit.mean())
    return res

def mAP_at_k(emb, labels, k=10):
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    S = emb @ emb.T
    np.fill_diagonal(S, -np.inf)
    APs=[]
    for i in range(len(labels)):
        order = np.argsort(-S[i])[:k]
        rel = (labels[order]==labels[i]).astype(np.float32)
        if rel.sum()==0: APs.append(0.0); continue
        prec = np.cumsum(rel)/ (np.arange(len(rel))+1)
        APs.append(float((prec*rel).sum()/rel.sum()))
    return {f'mAP@{k}': float(np.mean(APs))}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--model', choices=['dtop','resnet'], default='dtop')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--local_pool', choices=['gap','gem'], default='gap')
    args = ap.parse_args()

    cfg = CFG()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = FolderDataset(args.data_root, args.split, img_sizes=cfg.image_sizes, augment=False)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    if args.model == 'dtop':
        model = build_dtop(cfg.embed_dim, cfg.k_last, local_pool=args.local_pool, dpe=cfg.dpe)
    else:
        model = build_resnet(cfg.embed_dim)
    model.eval().to(device)
    load_ckpt(model, args.ckpt, map_location=device)

    embs, labs = [], []
    with torch.no_grad():
        for x,y,_ in tqdm(dl, desc='Embed'):
            x=x.to(device)
            e = model(x).cpu().numpy()
            embs.append(e); labs.append(y.numpy())
    E = np.concatenate(embs,0); L = np.concatenate(labs,0)
    res = recall_at_k(E, L, ks=(3, 5,10))
    res.update(mAP_at_k(E, L, k=3))
    res.update(mAP_at_k(E, L, k=5))
    res.update(mAP_at_k(E, L, k=10))
    print(res)

if __name__=='__main__':
    main()
