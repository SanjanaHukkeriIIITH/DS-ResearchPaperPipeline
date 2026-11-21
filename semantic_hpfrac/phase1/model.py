"""
Phase 1 intent model: frozen SciBERT features + one round of heterogeneous
message passing + an edge classifier.

Changes from hgnn_model.py:
  - Decay enters the attention logit additively:
        score_ij = <q_i * e_ij, k_j> / sqrt(d) - |lambda| * dt_ij
    so the unnormalised weight is exp(content score) * exp(-|lambda| dt),
    an exponential decay that is the same for any sign of the content score.
    (The April layer multiplied the logit by the decay, which pushes negative
    scores *up* with age.)
  - Message direction follows PyG's source -> target: a cited paper i
    aggregates from its citers j. Query comes from i, key/value from j.
  - A self term W_self h_i, so papers with no citers keep their own features.
  - Two attention outputs are kept for export: alpha (with decay, what the
    model uses) and alpha_content (decay term removed), so the metric can apply
    decay once, explicitly, instead of twice.

Ablation switches (Phase 1, ablation A):
  conv = "none"         edge MLP on projected SciBERT features, no graph
         "gat"          edge-aware attention, no decay
         "temporal_gat" with learnable decay
  use_authors           add author -> paper SAGE messages
(hop-2 on/off is done by dropping Hop-2 edges in train.py.)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, SAGEConv
from torch_geometric.utils import softmax

CITES = ("paper", "cites", "paper")
WRITES = ("author", "writes", "paper")


class TemporalGATConv(MessagePassing):
    def __init__(self, dim, edge_dim, use_decay=True, lambda_init=0.1):
        super().__init__(aggr="add", node_dim=0)
        self.W_q, self.W_k, self.W_v = (nn.Linear(dim, dim) for _ in range(3))
        self.W_e = nn.Linear(edge_dim, dim)
        self.W_self = nn.Linear(dim, dim)
        self.use_decay = use_decay
        self.lambda_decay = nn.Parameter(torch.tensor(float(lambda_init)), requires_grad=use_decay)

    @property
    def lam(self):
        return self.lambda_decay.abs() if self.use_decay else self.lambda_decay.new_zeros(())

    def forward(self, x, edge_index, edge_attr, delta_t):
        out = self.propagate(edge_index, q=self.W_q(x), k=self.W_k(x), v=self.W_v(x),
                             e=self.W_e(edge_attr), delta_t=delta_t.view(-1))
        return self.W_self(x) + out

    def message(self, q_i, k_j, v_j, e, delta_t, index, ptr, size_i):
        content = (q_i * e * k_j).sum(-1) / math.sqrt(q_i.size(-1))
        score = content - self.lam * delta_t
        alpha = softmax(score, index, ptr, size_i)
        self._alpha = alpha.detach()
        self._alpha_content = softmax(content, index, ptr, size_i).detach()
        return v_j * alpha.unsqueeze(-1)


class IntentModel(nn.Module):
    def __init__(self, paper_dim=768, author_dim=768, edge_dim=768, hidden=64,
                 conv="temporal_gat", use_authors=True, dropout=0.5, num_intents=3):
        super().__init__()
        if conv not in ("none", "gat", "temporal_gat"):
            raise ValueError(conv)
        self.conv_type, self.use_authors = conv, use_authors and conv != "none"
        self.paper_proj = nn.Linear(paper_dim, hidden)
        if conv != "none":
            self.cites = TemporalGATConv(hidden, edge_dim, use_decay=(conv == "temporal_gat"))
        if self.use_authors:
            self.author_proj = nn.Linear(author_dim, hidden)
            self.writes = SAGEConv((hidden, hidden), hidden, root_weight=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + edge_dim + 1, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, num_intents))

    def node_states(self, data):
        h = F.relu(self.paper_proj(data["paper"].x))
        if self.conv_type == "none":
            return h
        e = data[CITES]
        out = self.cites(h, e.edge_index, e.edge_attr, e.delta_t)
        if self.use_authors:
            a = F.relu(self.author_proj(data["author"].x))
            out = out + self.writes((a, h), data[WRITES].edge_index)
        return F.relu(out)

    def forward(self, data, edge_ids):
        """Intent logits for the citation edges listed in edge_ids."""
        h = self.node_states(data)
        e = data[CITES]
        src, dst = e.edge_index[:, edge_ids]
        feats = torch.cat([h[src], h[dst], e.edge_attr[edge_ids], e.delta_t[edge_ids] / 10.0], dim=-1)
        return self.head(self.drop(feats))

    def attention(self):
        """(alpha, alpha_content) from the last forward pass, or (None, None) without a graph."""
        if self.conv_type == "none":
            return None, None
        return self.cites._alpha, self.cites._alpha_content

    @property
    def lam(self):
        return float(self.cites.lam.detach()) if self.conv_type == "temporal_gat" else 0.0
