import numpy as np
import pandas as pd
import scipy.sparse as sp
from typing import Dict, Tuple, Optional
from tqdm import tqdm

def _normalize_adj(adj: sp.coo_matrix) -> sp.coo_matrix:
    adj_ = adj + sp.eye(adj.shape[0], dtype=np.float32, format='coo')
    rowsum = np.array(adj_.sum(1)).flatten()
    d_inv_sqrt = np.power(rowsum, -0.5, where=rowsum > 0)
    d_inv_sqrt[~np.isfinite(d_inv_sqrt)] = 0.0
    D_inv_sqrt = sp.diags(d_inv_sqrt)
    return (D_inv_sqrt @ adj_ @ D_inv_sqrt).tocoo()

def sparse_mx_to_torch_sparse_tensor(sparse_mx: sp.coo_matrix):
    import torch
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data.astype(np.float32))
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape)

# -------------------------
# 向量化 + tqdm 前處理
# -------------------------
def build_graph_and_features(
    txn_csv: str,
    max_edges: Optional[int] = None,
    chunksize: Optional[int] = None,
    show_tqdm: bool = True
) -> Tuple[sp.coo_matrix, np.ndarray, Dict[str, int], Dict[int, str]]:
    """
    從交易建立無向圖與輕量節點特徵（向量化）。
    features (N, F)：
      [out_deg, in_deg, total_deg, log1p_amt_out, log1p_amt_in,
       frac_self_txn, type01_frac_from, type01_frac_to, ch_03_frac, ch_04_frac]
    - chunksize: 大檔用分塊讀
    - max_edges: 限制讀入交易筆數（除錯用）
    - show_tqdm: 讀取/前處理過程顯示 tqdm
    """
    cols = ["from_acct","from_acct_type","to_acct","to_acct_type",
            "is_self_txn","txn_amt","txn_date","txn_time","currency_type","channel_type"]

    if chunksize is None:
        # -------- 單次讀檔：用「階段式進度條」呈現 --------
        bar = tqdm(total=10, desc="Preprocess", unit="step", disable=not show_tqdm, dynamic_ncols=True)

        df = pd.read_csv(txn_csv, usecols=cols)
        if max_edges is not None and len(df) > max_edges:
            df = df.iloc[:max_edges]
        bar.update(1)  # read_csv

        # 編碼帳戶
        accounts = pd.unique(pd.concat([df['from_acct'].astype(str), df['to_acct'].astype(str)], ignore_index=True))
        id2idx = {a: i for i, a in enumerate(accounts)}
        idx2id = {i: a for a, i in id2idx.items()}
        n = len(id2idx)
        bar.update(1)  # factorize accounts

        f = df["from_acct"].astype(str).map(id2idx).values
        t = df["to_acct"].astype(str).map(id2idx).values
        bar.update(1)  # map indices

        # 各項統計（向量化）
        out_deg = np.bincount(f, minlength=n).astype(np.float64); bar.update(1)
        in_deg  = np.bincount(t, minlength=n).astype(np.float64); bar.update(1)

        amt = pd.to_numeric(df["txn_amt"], errors="coerce").fillna(0.0).values
        amt_out = np.bincount(f, weights=amt, minlength=n).astype(np.float64)
        amt_in  = np.bincount(t, weights=amt, minlength=n).astype(np.float64); bar.update(1)

        self_cnt = np.bincount(f[f==t], minlength=n).astype(np.float64); bar.update(1)

        ft = df["from_acct_type"].astype(str).values
        tt = df["to_acct_type"].astype(str).values
        type_from_total = np.bincount(f[pd.notna(df["from_acct_type"])], minlength=n).astype(np.float64)
        type_to_total   = np.bincount(t[pd.notna(df["to_acct_type"])],   minlength=n).astype(np.float64)
        type_from01     = np.bincount(f[ft=="01"], minlength=n).astype(np.float64)
        type_to01       = np.bincount(t[tt=="01"], minlength=n).astype(np.float64); bar.update(1)

        ct = df["channel_type"].astype(str).values
        ch_total = np.bincount(np.concatenate([f, t]), minlength=n).astype(np.float64)
        ch03 = np.bincount(np.concatenate([f[ct=="03"], t[ct=="03"]]), minlength=n).astype(np.float64)
        ch04 = np.bincount(np.concatenate([f[ct=="04"], t[ct=="04"]]), minlength=n).astype(np.float64); bar.update(1)

        u, v = f, t
        # 構建無向邊 + 去重
        a = np.minimum(u, v); b = np.maximum(u, v)
        und_u = np.concatenate([a, b]); und_v = np.concatenate([b, a])
        edges = np.stack([und_u, und_v], axis=1)
        edges = np.unique(edges, axis=0)
        data = np.ones(edges.shape[0], dtype=np.float32)
        adj = sp.coo_matrix((data, (edges[:,0], edges[:,1])), shape=(n, n), dtype=np.float32)
        bar.update(1)  # build adj

    else:
        # -------- 分塊讀檔：兩條 tqdm（掃帳戶 / 建圖特徵）--------
        acct_uniques = set()
        est_rows = 0
        for ch in tqdm(pd.read_csv(txn_csv, usecols=["from_acct","to_acct"], chunksize=chunksize),
                       desc="Scan accounts", unit="chunk", disable=not show_tqdm, dynamic_ncols=True):
            acct_uniques.update(ch["from_acct"].astype(str).unique())
            acct_uniques.update(ch["to_acct"].astype(str).unique())
            est_rows += len(ch)
            if max_edges is not None and est_rows >= max_edges:
                break

        accounts = np.array(sorted(acct_uniques), dtype=str)
        id2idx = {a: i for i, a in enumerate(accounts)}
        idx2id = {i: a for a, i in id2idx.items()}
        n = len(id2idx)

        out_deg = np.zeros(n, dtype=np.float64)
        in_deg  = np.zeros(n, dtype=np.float64)
        amt_out = np.zeros(n, dtype=np.float64)
        amt_in  = np.zeros(n, dtype=np.float64)
        self_cnt = np.zeros(n, dtype=np.float64)

        type_from01 = np.zeros(n, dtype=np.float64)
        type_to01   = np.zeros(n, dtype=np.float64)
        type_from_total = np.zeros(n, dtype=np.float64)
        type_to_total   = np.zeros(n, dtype=np.float64)

        ch03 = np.zeros(n, dtype=np.float64)
        ch04 = np.zeros(n, dtype=np.float64)
        ch_total = np.zeros(n, dtype=np.float64)

        edge_u, edge_v = [], []
        seen_rows = 0

        for ch in tqdm(pd.read_csv(txn_csv, usecols=cols, chunksize=chunksize),
                       desc="Build graph/features", unit="chunk", disable=not show_tqdm, dynamic_ncols=True):
            if max_edges is not None:
                remaining = max_edges - seen_rows
                if remaining <= 0:
                    break
                if len(ch) > remaining:
                    ch = ch.iloc[:remaining]
            seen_rows += len(ch)

            f = ch["from_acct"].astype(str).map(id2idx).values
            t = ch["to_acct"].astype(str).map(id2idx).values

            np.add.at(out_deg, f, 1)
            np.add.at(in_deg,  t, 1)

            amt = pd.to_numeric(ch["txn_amt"], errors="coerce").fillna(0.0).values
            np.add.at(amt_out, f, amt)
            np.add.at(amt_in,  t, amt)

            same = (f == t)
            np.add.at(self_cnt, f[same], 1)

            ft = ch["from_acct_type"].astype(str).values
            tt = ch["to_acct_type"].astype(str).values
            np.add.at(type_from_total, f[pd.notna(ch["from_acct_type"])], 1)
            np.add.at(type_to_total,   t[pd.notna(ch["to_acct_type"])],   1)
            np.add.at(type_from01, f[ft=="01"], 1)
            np.add.at(type_to01,   t[tt=="01"], 1)

            ct = ch["channel_type"].astype(str).values
            idx_all = np.concatenate([f, t])
            np.add.at(ch_total, idx_all, 1)
            np.add.at(ch03, np.concatenate([f[ct=="03"], t[ct=="03"]]), 1)
            np.add.at(ch04, np.concatenate([f[ct=="04"], t[ct=="04"]]), 1)

            edge_u.append(f); edge_v.append(t)

        u = np.concatenate(edge_u); v = np.concatenate(edge_v)

        a = np.minimum(u, v); b = np.maximum(u, v)
        und_u = np.concatenate([a, b]); und_v = np.concatenate([b, a])
        edges = np.stack([und_u, und_v], axis=1)
        edges = np.unique(edges, axis=0)
        data = np.ones(edges.shape[0], dtype=np.float32)
        adj = sp.coo_matrix((data, (edges[:,0], edges[:,1])), shape=(n, n), dtype=np.float32)

    # ---- 統一收尾：組特徵 + 標準化（這兩步也列入 tqdm）----
    # 這裡的累積器在兩條路徑都已存在
    total_deg = (out_deg + in_deg)
    with np.errstate(divide='ignore', invalid='ignore'):
        frac_self = np.divide(self_cnt, total_deg, out=np.zeros_like(self_cnt), where=total_deg > 0)
        type_from01_frac = np.divide(type_from01, type_from_total, out=np.zeros_like(type_from01), where=type_from_total > 0)
        type_to01_frac   = np.divide(type_to01,   type_to_total,   out=np.zeros_like(type_to01),   where=type_to_total > 0)
        ch03_frac = np.divide(ch03, ch_total, out=np.zeros_like(ch03), where=ch_total > 0)
        ch04_frac = np.divide(ch04, ch_total, out=np.zeros_like(ch04), where=ch_total > 0)

    feats = np.stack([
        out_deg, in_deg, total_deg,
        np.log1p(amt_out), np.log1p(amt_in),
        frac_self, type_from01_frac, type_to01_frac,
        ch03_frac, ch04_frac
    ], axis=1).astype(np.float32)

    # 標準化也顯示一下
    if chunksize is None:
        # 單次路徑：延用階段式條
        bar.update(1)  # stack feats
        mu = feats.mean(axis=0, keepdims=True)
        std = feats.std(axis=0, keepdims=True) + 1e-6
        feats = (feats - mu) / std
        bar.update(1)  # normalize
        bar.close()
    else:
        # 分塊路徑：用 mini 進度條提示
        with tqdm(total=2, desc="Finalize features", unit="step", disable=not show_tqdm, dynamic_ncols=True) as fb:
            mu = feats.mean(axis=0, keepdims=True)
            std = feats.std(axis=0, keepdims=True) + 1e-6
            fb.update(1)
            feats = (feats - mu) / std
            fb.update(1)

    return adj, feats, id2idx, idx2id

def build_labels(
    alert_csv: str,
    id2idx: Dict[str, int],
    neg_ratio: float = 1.0,
    seed: int = 42,
    val_ratio: float = 0.2
):
    rng = np.random.default_rng(seed)
    df = pd.read_csv(alert_csv)
    pos_ids = [id2idx[a] for a in df['acct'].astype(str).values if a in id2idx]

    if len(pos_ids) == 0:
        raise ValueError("No positive (alert) accounts found in graph.")

    all_nodes = np.arange(len(id2idx))
    pos_set = set(pos_ids)
    neg_pool = np.array([i for i in all_nodes if i not in pos_set], dtype=np.int64)

    n_neg = int(len(pos_ids) * neg_ratio)
    n_neg = min(n_neg, len(neg_pool))
    neg_ids = rng.choice(neg_pool, size=n_neg, replace=False)

    X_idx = np.concatenate([pos_ids, neg_ids])
    y_lab = np.concatenate([np.ones(len(pos_ids), dtype=np.float32),
                            np.zeros(len(neg_ids), dtype=np.float32)])

    perm = rng.permutation(len(X_idx))
    X_idx = X_idx[perm]; y_lab = y_lab[perm]

    n_val = int(np.floor(len(X_idx) * val_ratio))
    val_idx = X_idx[:n_val]; val_y = y_lab[:n_val]
    train_idx = X_idx[n_val:]; train_y = y_lab[n_val:]
    return train_idx, train_y, val_idx, val_y

def load_pipeline(
    train_csv: str,
    alert_csv: str,
    neg_ratio: float = 1.0,
    seed: int = 42,
    val_ratio: float = 0.2,
    max_edges: Optional[int] = None,
    chunksize: Optional[int] = None,
    show_tqdm: bool = True
):
    adj, feats, id2idx, idx2id = build_graph_and_features(
        train_csv, max_edges=max_edges, chunksize=chunksize, show_tqdm=show_tqdm
    )
    adj_norm = _normalize_adj(adj)
    train_idx, train_y, val_idx, val_y = build_labels(alert_csv, id2idx, neg_ratio, seed, val_ratio)

    return {
        "adj": adj,
        "adj_norm": adj_norm,
        "features": feats,
        "id2idx": id2idx,
        "idx2id": idx2id,
        "train_idx": train_idx,
        "train_y": train_y,
        "val_idx": val_idx,
        "val_y": val_y
    }

def load_graph_only(
    train_csv: str,
    max_edges: Optional[int] = None,
    chunksize: Optional[int] = None,
    show_tqdm: bool = True
):
    adj, feats, id2idx, idx2id = build_graph_and_features(
        train_csv, max_edges=max_edges, chunksize=chunksize, show_tqdm=show_tqdm
    )
    adj_norm = _normalize_adj(adj)
    return {
        "adj": adj,
        "adj_norm": adj_norm,
        "features": feats,
        "id2idx": id2idx,
        "idx2id": idx2id
    }
