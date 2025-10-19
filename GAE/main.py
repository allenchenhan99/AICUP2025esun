import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

from dataloader import (
    load_pipeline,
    load_graph_only,
    sparse_mx_to_torch_sparse_tensor
)
from model import GCNModelVAE
from evaluate import (
    recon_pairwise_bce, node_cls_loss, kl_loss,
    sample_edge_pairs, prf1_from_logits
)

def set_seed(seed: int):
    import random
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def save_checkpoint(path, model, clf, args, best_f1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "clf_state": clf.state_dict(),
        "meta": {
            "hidden1": args.hidden1,
            "hidden2": args.hidden2,
            "dropout": args.dropout,
            "best_val_f1": best_f1,
        }
    }, path)
    print(f"[Checkpoint] saved to: {path}")

def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Info] Device: {device} | CUDA available: {torch.cuda.is_available()}")

    data = load_pipeline(
        train_csv=args.train_csv,
        alert_csv=args.alert_csv,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
        val_ratio=0.2,  # 8:2
        max_edges=args.max_edges,
        chunksize=args.chunksize,
        show_tqdm=args.preproc_tqdm
    )

    print(f"[Info] Graph built: nodes={len(data['id2idx'])}, adj_nnz={data['adj'].nnz}, "
          f"labeled_train={len(data['train_idx'])}, labeled_val={len(data['val_idx'])}")

    features = torch.tensor(data["features"], dtype=torch.float32, device=device)
    adj_norm = sparse_mx_to_torch_sparse_tensor(data["adj_norm"]).coalesce().to(device)
    adj_full = data["adj"]

    model = GCNModelVAE(
        input_feat_dim=features.shape[1],
        hidden_dim1=args.hidden1,
        hidden_dim2=args.hidden2,
        dropout=args.dropout
    ).to(device)
    clf = nn.Linear(args.hidden2, 1).to(device)

    params = list(model.parameters()) + list(clf.parameters())
    optimizer = optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    train_idx = torch.tensor(data["train_idx"], dtype=torch.long, device=device)
    train_y = torch.tensor(data["train_y"], dtype=torch.float32, device=device)
    val_idx = torch.tensor(data["val_idx"], dtype=torch.long, device=device)
    val_y = torch.tensor(data["val_y"], dtype=torch.float32, device=device)

    rng = np.random.default_rng(args.seed)
    best_f1 = -1.0

    bar = trange(1, args.epochs + 1, desc="Epoch", unit="ep", dynamic_ncols=True)
    for epoch in bar:
        model.train(); clf.train()
        optimizer.zero_grad()

        mu, logvar = model.encode(features, adj_norm)
        z = model.reparameterize(mu, logvar)

        pos_e, neg_e = sample_edge_pairs(adj_full, num_samples=args.edge_samples, rng=rng)
        loss_recon = recon_pairwise_bce(z, pos_e, neg_e, device=features.device)

        logits_train = clf(z[train_idx]).squeeze(1)
        loss_cls = node_cls_loss(logits_train, train_y)

        loss_kl = kl_loss(mu, logvar)
        loss = loss_recon + args.kl_weight * loss_kl + args.cls_weight * loss_cls
        loss.backward()
        optimizer.step()

        model.eval(); clf.eval()
        with torch.no_grad():
            mu_eval, _ = model.encode(features, adj_norm)
            logits_val = clf(mu_eval[val_idx]).squeeze(1)
            p, r, f1 = prf1_from_logits(logits_val, val_y, thr=args.cls_thr)

        bar.set_postfix({"loss": f"{loss.item():.3f}", "F1": f"{f1:.3f}"})

        if f1 > best_f1:
            best_f1 = f1
            save_checkpoint(args.model_out, model, clf, args, best_f1)

        if epoch % args.log_every == 0 or epoch == 1:
            print(f"[Epoch {epoch:03d}] total={loss.item():.4f} | recon={loss_recon.item():.4f} | "
                  f"kl={loss_kl.item():.4f} | cls={loss_cls.item():.4f} || VAL: P={p:.3f} R={r:.3f} F1={f1:.3f}")

    print(f"[Best] VAL F1={best_f1:.3f}")

def predict(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"[Info] Device: {device} | CUDA available: {torch.cuda.is_available()}")

    graph = load_graph_only(train_csv=args.train_csv, max_edges=args.max_edges, chunksize=args.chunksize, show_tqdm=args.preproc_tqdm)
    print(f"[Info] Graph built for predict: nodes={len(graph['id2idx'])}, adj_nnz={graph['adj'].nnz}")

    features = torch.tensor(graph["features"], dtype=torch.float32, device=device)
    adj_norm = sparse_mx_to_torch_sparse_tensor(graph["adj_norm"]).coalesce().to(device)
    id2idx = graph["id2idx"]

    if args.predict_csv is None:
        raise ValueError("--predict mode requires --predict_csv")
    df_pred = pd.read_csv(args.predict_csv)
    accts = df_pred["acct"].astype(str).tolist()

    idx_list, missing = [], []
    for a in accts:
        (idx_list.append(id2idx[a]) if a in id2idx else missing.append(a))
    if len(idx_list) == 0:
        raise ValueError("No accounts in predict_csv were found in the graph built from train_csv.")
    idx_tensor = torch.tensor(idx_list, dtype=torch.long, device=device)

    ckpt = torch.load(args.model_path, map_location=device)
    meta = ckpt.get("meta", {})
    hidden1 = meta.get("hidden1", args.hidden1)
    hidden2 = meta.get("hidden2", args.hidden2)
    dropout = meta.get("dropout", args.dropout)

    model = GCNModelVAE(
        input_feat_dim=features.shape[1],
        hidden_dim1=hidden1,
        hidden_dim2=hidden2,
        dropout=dropout
    ).to(device)
    clf = nn.Linear(hidden2, 1).to(device)
    model.load_state_dict(ckpt["model_state"])
    clf.load_state_dict(ckpt["clf_state"])
    model.eval(); clf.eval()

    with torch.no_grad():
        mu, _ = model.encode(features, adj_norm)
        logits = clf(mu[idx_tensor]).squeeze(1)
        probs = torch.sigmoid(logits).cpu().numpy()

    labels = (probs >= args.pred_thr).astype(np.int32)
    out_df = pd.DataFrame({
        "acct": [accts[i] for i, _ in enumerate(idx_list)],
        "label": labels
    })
    os.makedirs(os.path.dirname(args.pred_out), exist_ok=True)
    out_df.to_csv(args.pred_out, index=False)
    print(f"[Predict] wrote {len(out_df)} rows (binary @ thr={args.pred_thr}) to: {args.pred_out}")

    if missing:
        print(f"[Warn] {len(missing)} accounts not found in graph. (e.g. {missing[:5]}...)")

def parse_arguments():
    p = argparse.ArgumentParser()

    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="train mode")
    mode.add_argument("--predict", action="store_true", help="predict mode")

    p.add_argument("--train_csv", type=str, default="./dataset/acct_transaction.csv")
    p.add_argument("--alert_csv", type=str, default="./dataset/acct_alert.csv")
    p.add_argument("--model_out", type=str, default="./GAE/checkpoints/gae_ckpt.pt")

    p.add_argument("--model_path", type=str, default="./checkpoints/gae_ckpt.pt", help="checkpoint path (predict)")
    p.add_argument("--predict_csv", type=str, default="./dataset/acct_predict.csv", help="accounts to score csv (predict)")
    p.add_argument("--pred_out", type=str, default="./GAE/predict_probs2.csv")
    p.add_argument("--pred_thr", type=float, default=0.7, help="將機率轉二元標籤的閾值，預設 0.5")

    # perf controls
    p.add_argument("--chunksize", type=int, default=None, help="pandas read_csv chunksize for large files")
    p.add_argument("--max_edges", type=int, default=None, help="limit number of transactions read (debug)")
    p.add_argument("--preproc_tqdm", type=bool, default=True, help="show tqdm during preprocessing")

    # hyperparams
    p.add_argument("--hidden1", type=int, default=64)
    p.add_argument("--hidden2", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--kl_weight", type=float, default=1.0)
    p.add_argument("--cls_weight", type=float, default=1.0)
    p.add_argument("--cls_thr", type=float, default=0.5)
    p.add_argument("--edge_samples", type=int, default=5000)
    p.add_argument("--neg_ratio", type=float, default=1.0)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_every", type=int, default=10)

    args = p.parse_args()

    # path checks
    def _must_exist(path, name):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{name} not found: {os.path.abspath(path)}")
    if args.train:
        _must_exist(args.train_csv, "--train_csv")
        _must_exist(args.alert_csv, "--alert_csv")
    if args.predict:
        _must_exist(args.train_csv, "--train_csv")
        if not args.model_path or not args.predict_csv:
            p.error("--predict requires --model_path and --predict_csv")
        _must_exist(args.model_path, "--model_path")
        _must_exist(args.predict_csv, "--predict_csv")
    return args

if __name__ == "__main__":
    args = parse_arguments()
    if args.train:
        train(args)
    else:
        predict(args)
