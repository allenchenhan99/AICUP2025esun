import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_fscore_support

@torch.no_grad()
def prf1_from_logits(logits: torch.Tensor, y_true: torch.Tensor, thr: float = 0.5):
    y_prob = torch.sigmoid(logits).cpu().numpy()
    y_hat = (y_prob >= thr).astype(np.int32)
    y_true_np = y_true.cpu().numpy().astype(np.int32)
    p, r, f1, _ = precision_recall_fscore_support(y_true_np, y_hat, average='binary', zero_division=0)
    return float(p), float(r), float(f1)

def node_cls_loss(logits: torch.Tensor, y_true: torch.Tensor):
    return F.binary_cross_entropy_with_logits(logits, y_true)

def kl_loss(mu: torch.Tensor, logvar: torch.Tensor):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - torch.exp(logvar))

def sample_edge_pairs(adj_coo, num_samples: int, rng: np.random.Generator):
    import scipy.sparse as sp
    adj = adj_coo.tocoo(copy=True)
    A = sp.triu(adj, 1).tocoo()
    pos_edges = np.vstack([A.row, A.col]).T
    if len(pos_edges) == 0:
        raise ValueError("No positive edges to sample.")
    num = min(num_samples, len(pos_edges))
    sel = rng.choice(len(pos_edges), size=num, replace=False)
    pos_sel = pos_edges[sel]

    existing = set(map(tuple, pos_edges))
    n = adj.shape[0]
    neg = []
    while len(neg) < num:
        u = int(rng.integers(0, n)); v = int(rng.integers(0, n))
        if u == v: continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in existing: continue
        neg.append((a, b))
    neg_sel = np.array(neg, dtype=np.int64)
    return pos_sel, neg_sel

def recon_pairwise_bce(z: torch.Tensor, pos_edges: np.ndarray, neg_edges: np.ndarray, device=None):
    if device is None:
        device = z.device
    pos = torch.as_tensor(pos_edges, dtype=torch.long, device=device)
    neg = torch.as_tensor(neg_edges, dtype=torch.long, device=device)

    def logits_for(pairs):
        vi = z[pairs[:, 0]]
        vj = z[pairs[:, 1]]
        return torch.sum(vi * vj, dim=1)

    pos_logits = logits_for(pos)
    neg_logits = logits_for(neg)
    pos_loss = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
    neg_loss = F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
    return pos_loss + neg_loss
