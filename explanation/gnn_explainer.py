"""Subgraph extraction (paper Sec. III-E): GNNExplainer-style edge-mask optimisation.

For a target node v of snapshot G_t:
  1. restrict candidates to the L-hop computation subgraph of v (L = #GNN layers = 2);
  2. learn a soft edge mask m in [0,1]^E whose messages (PyG `set_masks`) and
     neighbourhood aggregation preserve v's raw anomaly score
        loss = ((s_masked - s_orig)/|s_orig|)^2 + c_size * sum(m) + c_ent * H(m);
  3. keep the top-k edges by mask value (k = max subgraph size, default 15);
  4. choose the best of `n_restarts` initialisations by Fidelity+.

Fidelity (evaluated by REAL edge removal, not by mask re-weighting), with
s(.) the node's raw anomaly score:
  Fid+  = (s(G)   - s(G \\ S)) / |s(G)|   necessity : anomaly evidence lost when S is removed
  Fid-  = (s(G)   - s(S))      / |s(G)|   sufficiency: evidence lost when ONLY S is kept (lower is better)
  Sparsity = 1 - |S| / |E_cand|            (E_cand = edges of the L-hop computation subgraph)
Reference: Ying et al., NeurIPS 2019 (arXiv:1903.03894).
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data
from torch_geometric.utils import k_hop_subgraph
from torch_geometric.explain.algorithm.utils import set_masks, clear_masks

from config import SWAT_PROCESS_OF


@torch.no_grad()
def faithfulness_for_mask(model, data, node_idx, edge_mask_bool, s0=None, cand_mask=None,
                          n_random=5, seed=0, device="cpu"):
    """Fidelity+/-/sparsity of a boolean edge mask over the ORIGINAL graph (real removal)."""
    model.eval()
    x, ei = data.x.to(device), data.edge_index.to(device)
    bm = edge_mask_bool.bool().to(device)
    if s0 is None:
        s0 = float(model.raw_score(x, ei)[node_idx])
    den = abs(s0) + 1e-8
    s_drop = float(model.raw_score(x, ei[:, ~bm])[node_idx]) if (~bm).any() else 0.0
    s_keep = float(model.raw_score(x, ei[:, bm])[node_idx]) if bm.any() else 0.0
    n_sel = int(bm.sum().item())
    n_cand = int(cand_mask.sum().item()) if cand_mask is not None else ei.shape[1]
    # random-edge baseline of the same size (drawn from the candidate edges)
    rng = np.random.default_rng(seed + int(node_idx))
    pool = np.where((cand_mask if cand_mask is not None else torch.ones(ei.shape[1], dtype=torch.bool)).cpu().numpy())[0]
    rnd = []
    for _ in range(n_random):
        if len(pool) == 0 or n_sel == 0: break
        pick = rng.choice(pool, size=min(n_sel, len(pool)), replace=False)
        m = torch.ones(ei.shape[1], dtype=torch.bool, device=device); m[torch.as_tensor(pick, device=device)] = False
        rnd.append((s0 - float(model.raw_score(x, ei[:, m])[node_idx])) / den)
    return {
        "fidelity_plus": round((s0 - s_drop) / den, 4),
        "fidelity_minus": round((s0 - s_keep) / den, 4),
        "fidelity_plus_random": round(float(np.mean(rnd)), 4) if rnd else None,
        "sparsity": round(1.0 - n_sel / max(n_cand, 1), 4),
        "selected_edges": n_sel, "candidate_edges": n_cand, "total_edges": int(ei.shape[1]),
        "orig_raw_score": round(s0, 6),
    }


class StructXAIExplainerV2:
    def __init__(self, model, n_epochs=150, lr=0.02, size_coef=0.005, entropy_coef=1.0,
                 top_k_edges=15, n_restarts=3, num_hops=2, device="cpu"):
        self.model = model.to(device).eval()
        self.n_epochs, self.lr = n_epochs, lr
        self.size_coef, self.entropy_coef = size_coef, entropy_coef
        self.top_k, self.n_restarts, self.num_hops = top_k_edges, n_restarts, num_hops
        self.device = device

    def explain_node(self, data, node_idx):
        x, ei = data.x.to(self.device), data.edge_index.to(self.device)
        with torch.no_grad():
            s0 = float(self.model.raw_score(x, ei)[node_idx])
        _, _, _, cand = k_hop_subgraph(int(node_idx), self.num_hops, ei, num_nodes=x.shape[0])
        best, best_fid = None, -1e9
        for rid in range(self.n_restarts):
            res = self._single_run(data, node_idx, s0, rid, cand)
            if res["faithfulness"]["fidelity_plus"] > best_fid:
                best_fid, best = res["faithfulness"]["fidelity_plus"], res
        best["node_idx"] = int(node_idx)
        return best

    def _single_run(self, data, node_idx, s0, restart_id, cand):
        x, ei = data.x.to(self.device), data.edge_index.to(self.device)
        E = ei.shape[1]
        if restart_id == 0:
            init = torch.zeros(E, device=self.device)
        elif restart_id == 1:
            init = ((ei[0] == node_idx) | (ei[1] == node_idx)).float() * 2.0
        else:
            torch.manual_seed(restart_id * 137 + int(node_idx))
            init = torch.rand(E, device=self.device) * 2 - 1
        raw = nn.Parameter(init.clone())
        opt = torch.optim.Adam([raw], lr=self.lr)
        for _ in range(self.n_epochs):
            opt.zero_grad()
            w = torch.sigmoid(raw)
            set_masks(self.model.encoder, raw, ei, apply_sigmoid=True)
            try:
                pred = self.model.raw_score(x, ei, edge_weight=w)[node_idx]
            finally:
                clear_masks(self.model.encoder)
            wc = w[cand]
            ent = -(wc * torch.log(wc.clamp(1e-8)) + (1 - wc) * torch.log((1 - wc).clamp(1e-8)))
            loss = (((pred - s0) / (abs(s0) + 1e-6)) ** 2
                    + self.size_coef * wc.sum() + self.entropy_coef * ent.mean())
            loss.backward(); opt.step()

        with torch.no_grad():
            soft = torch.sigmoid(raw).cpu()
            soft_c = soft.clone(); soft_c[~cand.cpu()] = 0.0         # non-candidates carry no evidence
            k = min(self.top_k, int(cand.sum().item()))
            topk_idx = torch.topk(soft_c, k).indices
            binary = torch.zeros(E); binary[topk_idx] = 1.0

        sel = ei[:, binary.bool().to(self.device)].cpu()
        ns = torch.unique(torch.cat([sel.flatten(), torch.tensor([int(node_idx)])]))
        old2new = {int(v): i for i, v in enumerate(ns)}
        r_src = torch.tensor([old2new[int(v)] for v in sel[0]], dtype=torch.long)
        r_dst = torch.tensor([old2new[int(v)] for v in sel[1]], dtype=torch.long)
        subgraph = Data(x=data.x[ns], edge_index=torch.stack([r_src, r_dst]), num_nodes=len(ns))
        faith = faithfulness_for_mask(self.model, data, node_idx, binary.bool(), s0=s0,
                                      cand_mask=cand, device=self.device)
        return {"edge_mask": soft_c, "binary_mask": binary, "node_subset": ns.numpy(),
                "subgraph": subgraph, "faithfulness": faith, "orig_score": s0,
                "restart_id": restart_id, "cand_mask": cand.cpu()}

    @torch.no_grad()
    def compute_explanation_auc(self, datas, explanations, node_indices):
        """Auxiliary: AUROC of mask values vs. 'edge touches the target's plant stage'."""
        aucs = []
        for data, expl, nidx in zip(datas, explanations, node_indices):
            tgt = SWAT_PROCESS_OF.get(int(nidx), "P1")
            src, dst = data.edge_index[0].numpy(), data.edge_index[1].numpy()
            gt = np.array([1 if SWAT_PROCESS_OF.get(int(src[i])) == tgt or SWAT_PROCESS_OF.get(int(dst[i])) == tgt
                           else 0 for i in range(len(src))], dtype=np.float32)
            cand = expl["cand_mask"].numpy()
            gt, sc = gt[cand], expl["edge_mask"].numpy()[cand]
            if 0 < gt.sum() < len(gt):
                try: aucs.append(roc_auc_score(gt, sc))
                except Exception: pass
        return float(np.mean(aucs)) if aucs else 0.0
