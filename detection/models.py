"""GNN anomaly detectors.

DOMINANT : 2-layer GCN encoder (in -> 128 -> 32), attribute + structure decoders.
SL-GAD   : 2-layer GAT encoder (4 heads x 32 = 128 -> 32), generative (masked
           feature reconstruction) + contrastive (node vs. neighbourhood) heads.

Both expose
  raw_score_batch(xb[B,N,F], edge_index)  -> [B,N]   (un-normalised node scores)
  raw_score(x[N,F], edge_index, edge_weight=None) -> [N]
  batch_loss(xb, edge_index)               -> scalar  (training objective)
and the legacy full-graph API (forward / loss / anomaly_score) used by the
`legacy_fusion` scoring mode.  SL-GAD's feature mask is deterministic at
inference so scores (and explanation fidelity) are reproducible.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj
from torch_geometric.nn import GCNConv, GATConv


def batch_edge_index(edge_index: torch.Tensor, B: int, N: int) -> torch.Tensor:
    """Block-diagonal copy of a fixed topology for B snapshots."""
    off = (torch.arange(B, device=edge_index.device) * N).view(B, 1, 1)
    return (edge_index.unsqueeze(0) + off).permute(1, 0, 2).reshape(2, -1)


class DOMINANTEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, embed_dim, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, embed_dim)
        self.drop = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.drop, training=self.training)
        return self.conv2(h, edge_index)


class DOMINANT(nn.Module):
    """DOMINANT (Ding et al., SDM 2019): GCN auto-encoder, loss = a*L_struct + (1-a)*L_attr."""
    def __init__(self, in_dim, hidden_dim=128, embed_dim=32, alpha=0.5, dropout=0.3):
        super().__init__()
        self.alpha = alpha
        self.encoder = DOMINANTEncoder(in_dim, hidden_dim, embed_dim, dropout)
        self.attr_dec = nn.Linear(embed_dim, in_dim)

    # ---- snapshot (batched, fixed topology) API --------------------------
    def _forward_batch(self, xb, edge_index):
        B, N, Fd = xb.shape
        ei_b = batch_edge_index(edge_index, B, N)
        z = self.encoder(xb.reshape(B * N, Fd), ei_b).reshape(B, N, -1)
        A_hat = torch.sigmoid(z @ z.transpose(1, 2))
        X_hat = self.attr_dec(z)
        return A_hat, X_hat

    def _dense_adj(self, edge_index, N, device):
        A = torch.zeros(N, N, device=device)
        A[edge_index[0], edge_index[1]] = 1.0
        return A

    def raw_score_batch(self, xb, edge_index):
        B, N, _ = xb.shape
        A_hat, X_hat = self._forward_batch(xb, edge_index)
        A = self._dense_adj(edge_index, N, xb.device)
        s_err = ((A.unsqueeze(0) - A_hat) ** 2).sum(-1)
        a_err = ((xb - X_hat) ** 2).sum(-1)
        return self.alpha * s_err + (1 - self.alpha) * a_err

    def raw_score(self, x, edge_index, edge_weight=None):
        return self.raw_score_batch(x.unsqueeze(0), edge_index)[0]

    def batch_loss(self, xb, edge_index):
        B, N, _ = xb.shape
        A_hat, X_hat = self._forward_batch(xb, edge_index)
        A = self._dense_adj(edge_index, N, xb.device).unsqueeze(0).expand(B, -1, -1)
        return self.alpha * F.mse_loss(A_hat, A) + (1 - self.alpha) * F.mse_loss(X_hat, xb)

    # ---- legacy full-graph API -------------------------------------------
    def forward(self, x, edge_index):
        z = self.encoder(x, edge_index)
        return torch.sigmoid(z @ z.T), self.attr_dec(z), z

    def loss(self, x, edge_index):
        N = x.size(0)
        A_hat, X_hat, _ = self.forward(x, edge_index)
        A = to_dense_adj(edge_index, max_num_nodes=N)[0]
        return (self.alpha * F.mse_loss(A_hat[:N, :N], A) + (1 - self.alpha) * F.mse_loss(X_hat, x))

    @torch.no_grad()
    def anomaly_score(self, x, edge_index):
        self.eval()
        N = x.size(0)
        A_hat, X_hat, _ = self.forward(x, edge_index)
        A = to_dense_adj(edge_index, max_num_nodes=N)[0]
        s_err = ((A[:N, :N] - A_hat[:N, :N]) ** 2).sum(dim=1)
        a_err = ((x - X_hat) ** 2).sum(dim=1)
        score = self.alpha * s_err + (1 - self.alpha) * a_err
        return (score - score.min()) / (score.max() - score.min() + 1e-8)


class SLGADEncoder(nn.Module):
    """GAT encoder (Velickovic et al., ICLR 2018)."""
    def __init__(self, in_dim, hidden_dim, embed_dim, n_heads=4, dropout=0.3):
        super().__init__()
        assert hidden_dim % n_heads == 0, "hidden_dim must be divisible by n_heads"
        self.gat1 = GATConv(in_dim, hidden_dim // n_heads, heads=n_heads, dropout=dropout, concat=True)
        self.gat2 = GATConv(hidden_dim, embed_dim, heads=1, dropout=dropout, concat=False)
        self.drop = dropout

    def forward(self, x, edge_index):
        h = F.elu(self.gat1(x, edge_index))
        h = F.dropout(h, p=self.drop, training=self.training)
        return self.gat2(h, edge_index)


class SLGAD(nn.Module):
    """SL-GAD (Zheng et al., TKDE 2021): generative + contrastive self-supervised GAD.
    node score = beta * reconstruction error + (1-beta) * (1 - cos(z_node, z_neigh)) / 2."""
    def __init__(self, in_dim, hidden_dim=128, embed_dim=32, n_heads=4, mask_rate=0.20,
                 temperature=0.50, beta=0.40, dropout=0.30):
        super().__init__()
        self.in_dim = in_dim
        self.mask_rate = mask_rate
        self.temperature = temperature
        self.beta = beta
        self.encoder = SLGADEncoder(in_dim, hidden_dim, embed_dim, n_heads, dropout)
        self.gen_decoder = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU(),
                                         nn.Linear(hidden_dim, in_dim))
        self.proj = nn.Sequential(nn.Linear(embed_dim, embed_dim), nn.ReLU(),
                                  nn.Linear(embed_dim, embed_dim))

    # -- masking: random while training, FIXED pattern at inference ----------
    def _mask_features(self, x):
        if self.training:
            mask = (torch.rand_like(x) > self.mask_rate).float()
        else:
            g = torch.Generator(device="cpu").manual_seed(1234)
            base = (torch.rand(x.shape[-2:], generator=g) > self.mask_rate).float().to(x.device)
            mask = base.expand_as(x)
        return x * mask, mask

    def _neighbour_mean(self, z, edge_index, edge_weight=None):
        N = z.size(0)
        w = (torch.ones(edge_index.shape[1], device=z.device) if edge_weight is None
             else edge_weight.to(z.device))
        agg = torch.zeros_like(z)
        cnt = torch.zeros(N, 1, device=z.device)
        agg.scatter_add_(0, edge_index[0].unsqueeze(1).expand(-1, z.size(1)),
                         z[edge_index[1]] * w.unsqueeze(1))
        cnt.scatter_add_(0, edge_index[0].unsqueeze(1), w.unsqueeze(1))
        return agg / cnt.clamp(min=1e-6)

    def _nt_xent(self, z_a, z_b):
        z_a = F.normalize(z_a, dim=1); z_b = F.normalize(z_b, dim=1)
        sim = (z_a * z_b).sum(dim=1) / self.temperature
        neg = (z_a @ z_b.T) / self.temperature
        return (-sim + torch.logsumexp(neg, dim=1)).mean()

    def _forward_flat(self, x, edge_index, edge_weight=None):
        x_masked, feat_mask = self._mask_features(x)
        z_gen = self.encoder(x_masked, edge_index)
        x_recon = self.gen_decoder(z_gen)
        z_node = self.proj(self.encoder(x, edge_index))
        z_neigh = self.proj(self.encoder(self._neighbour_mean(x, edge_index, edge_weight), edge_index))
        return x_recon, feat_mask, z_node, z_neigh, z_gen

    def _flat_score(self, x, x_recon, z_node, z_neigh):
        recon_err = ((x_recon - x) ** 2).mean(dim=1)
        dis = (1.0 - (F.normalize(z_node, dim=1) * F.normalize(z_neigh, dim=1)).sum(dim=1)) / 2.0
        return self.beta * recon_err + (1 - self.beta) * dis

    # ---- snapshot API -----------------------------------------------------
    def raw_score_batch(self, xb, edge_index):
        B, N, Fd = xb.shape
        ei_b = batch_edge_index(edge_index, B, N)
        xf = xb.reshape(B * N, Fd)
        # mask pattern must be shared across snapshots at inference: apply on [B,N,F] view
        x_masked, _ = self._mask_features(xb)
        z_gen = self.encoder(x_masked.reshape(B * N, Fd), ei_b)
        x_recon = self.gen_decoder(z_gen)
        z_node = self.proj(self.encoder(xf, ei_b))
        z_neigh = self.proj(self.encoder(self._neighbour_mean(xf, ei_b), ei_b))
        return self._flat_score(xf, x_recon, z_node, z_neigh).reshape(B, N)

    def raw_score(self, x, edge_index, edge_weight=None):
        x_recon, _, z_node, z_neigh, _ = self._forward_flat(x, edge_index, edge_weight)
        return self._flat_score(x, x_recon, z_node, z_neigh)

    def batch_loss(self, xb, edge_index):
        B, N, Fd = xb.shape
        ei_b = batch_edge_index(edge_index, B, N)
        xf = xb.reshape(B * N, Fd)
        x_recon, feat_mask, z_node, z_neigh, _ = self._forward_flat(xf, ei_b)
        gen_loss = ((x_recon - xf) ** 2 * feat_mask).sum(dim=1).mean()
        return gen_loss + self._nt_xent(z_node, z_neigh)

    # ---- legacy full-graph API -------------------------------------------
    def forward(self, x, edge_index):
        return self._forward_flat(x, edge_index)

    def loss(self, x, edge_index):
        x_recon, feat_mask, z_node, z_neigh, _ = self.forward(x, edge_index)
        return ((x_recon - x) ** 2 * feat_mask).sum(dim=1).mean() + self._nt_xent(z_node, z_neigh)

    @torch.no_grad()
    def anomaly_score(self, x, edge_index):
        self.eval()
        score = self.raw_score(x, edge_index)
        return (score - score.min()) / (score.max() - score.min() + 1e-8)
