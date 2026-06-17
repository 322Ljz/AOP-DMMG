"""AOP-DMMG model definition."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for peptide tokens."""

    def __init__(self, d_model: int, dropout: float = 0.3, max_len: int = 51):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


class EmbeddingLayer(nn.Module):
    """Token embedding followed by positional encoding and BiLSTM."""

    def __init__(self, vocab_size: int, d_model: int, dropout: float, token_max_len: int):
        super().__init__()
        self.src_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = PositionalEncoding(
            d_model,
            dropout=dropout,
            max_len=token_max_len,
        )

        self.bi_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model // 2,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.src_emb(input_ids)
        x = self.pos_emb(x.transpose(0, 1)).transpose(0, 1)
        x, _ = self.bi_lstm(x)
        return x


class TransformerBlock(nn.Module):
    """A standard self-attention block for sequence features."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.3):
        super().__init__()
        self.attention = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        attn_output, _ = self.attention(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.ff(x)
        return self.norm2(x + self.dropout(ff_output))

class SequenceBranch(nn.Module):
    """Embedding + BiLSTM + Transformer + parallel multi-scale CNN1D."""
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        d_ff: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        token_max_len: int,
    ):
        super().__init__()
        self.emb = EmbeddingLayer(vocab_size, d_model, dropout=dropout, token_max_len=token_max_len)
        self.transformer_blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ms_convs = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=1, padding=0),
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
                nn.Conv1d(d_model, d_model, kernel_size=5, padding=2),
            ]
        )
        self.ms_norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_model),
        )

    @staticmethod
    def masked_max_pool_1d(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return F.adaptive_max_pool1d(x.transpose(1, 2), 1).squeeze(-1)

        mask = mask.to(device=x.device, dtype=torch.bool)
        masked_x = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min)
        pooled = masked_x.max(dim=1).values
        return torch.nan_to_num(pooled, nan=0.0, posinf=20.0, neginf=-20.0)

    def forward(self, input_ids: torch.Tensor, sequence_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.emb(input_ids)
        key_padding_mask = None
        if sequence_mask is not None:
            key_padding_mask = ~sequence_mask.to(device=input_ids.device, dtype=torch.bool)

        for block in self.transformer_blocks:
            x = block(x, key_padding_mask=key_padding_mask)

        x = torch.nan_to_num(x, nan=0.0, posinf=20.0, neginf=-20.0)
        x_ch = x.transpose(1, 2)
        ms_outputs = [F.gelu(conv(x_ch)) for conv in self.ms_convs]
        x_ch = (ms_outputs[0] + ms_outputs[1] + ms_outputs[2]) / 3.0
        x = self.ms_norm(x + x_ch.transpose(1, 2))
        pooled = self.masked_max_pool_1d(x, sequence_mask)
        return self.fc(pooled)

class GraphConvolution(nn.Module):
    """Basic GCN layer: H' = A_norm H W."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.3):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x:
            Atom features, shape = (batch_residue, num_atoms, in_features)
        adj:
            Normalized adjacency, shape = (batch_residue, num_atoms, num_atoms)
        """
        x = torch.bmm(adj, x)
        x = self.linear(x)
        x = self.norm(x)
        x = F.gelu(x)
        x = self.dropout(x)
        return x


class ResidueGCNEncoder(nn.Module):
    """GCN encoder for one residue-level atom graph."""

    def __init__(
        self,
        atom_feature_dim: int = 21,
        hidden_dim: int = 128,
        residue_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.gcn1 = GraphConvolution(atom_feature_dim, hidden_dim, dropout)
        self.gcn2 = GraphConvolution(hidden_dim, hidden_dim, dropout)
        self.gcn3 = GraphConvolution(hidden_dim, residue_dim, dropout)

        self.output_norm = nn.LayerNorm(residue_dim)

    def forward(self, atom_features: torch.Tensor, adj: torch.Tensor, atom_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Parameters
        ----------
        atom_features:
            shape = (batch_residue, num_atoms, atom_feature_dim)
        adj:
            shape = (batch_residue, num_atoms, num_atoms)

        Returns
        -------
        residue_embedding:
            shape = (batch_residue, residue_dim)
        """
        h = self.gcn1(atom_features, adj)
        h = self.gcn2(h, adj)
        h = self.gcn3(h, adj)

        valid_residue = None
        if atom_mask is not None:
            atom_mask = atom_mask.to(device=h.device, dtype=torch.bool)
            valid_residue = atom_mask.any(dim=1)
            h = h.masked_fill(~atom_mask.unsqueeze(-1), torch.finfo(h.dtype).min)

        h = torch.max(h, dim=1).values
        h = torch.nan_to_num(h, nan=0.0, posinf=20.0, neginf=-20.0)
        if valid_residue is not None:
            h = h.masked_fill(~valid_residue.unsqueeze(-1), 0.0)
        h = self.output_norm(h)
        return h


class StructuralGCN(nn.Module):
    """
    Structure branch based on residue-level atom graphs.

    Each residue is represented as an atom graph and encoded by GCN.
    Then residue embeddings are pooled along the peptide sequence.
    """

    def __init__(
        self,
        max_atoms: int = 15,
        atom_feature_dim: int = 21,
        residue_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.max_atoms = max_atoms
        self.atom_feature_dim = atom_feature_dim

        self.residue_gcn = ResidueGCNEncoder(
            atom_feature_dim=atom_feature_dim,
            hidden_dim=128,
            residue_dim=residue_dim,
            dropout=dropout,
        )

        self.sequence_context = nn.Sequential(
            nn.Conv1d(residue_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def masked_max_pool_residue(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return x.max(dim=1).values

        mask = mask.to(device=x.device, dtype=torch.bool)
        masked_x = x.masked_fill(~mask.unsqueeze(-1), torch.finfo(x.dtype).min)
        pooled = masked_x.max(dim=1).values
        return torch.nan_to_num(pooled, nan=0.0, posinf=20.0, neginf=-20.0)

    def forward(self, graph: torch.Tensor, adj: torch.Tensor, residue_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch_size, seq_len, max_atoms, atom_feature_dim = graph.shape
        graph_flat = graph.reshape(batch_size * seq_len, max_atoms, atom_feature_dim)
        adj_flat = adj.reshape(batch_size * seq_len, max_atoms, max_atoms)

        # Valid atoms are rows whose feature vector is not all zero.
        atom_mask = graph_flat.abs().sum(dim=-1) > 0
        residue_embeddings = self.residue_gcn(graph_flat, adj_flat, atom_mask=atom_mask)
        residue_embeddings = residue_embeddings.reshape(batch_size, seq_len, -1)

        if residue_mask is not None:
            residue_mask = residue_mask.to(device=residue_embeddings.device, dtype=torch.bool)
            residue_embeddings = residue_embeddings * residue_mask.unsqueeze(-1).to(residue_embeddings.dtype)

        x = self.sequence_context(residue_embeddings.transpose(1, 2)).transpose(1, 2)
        pooled = self.masked_max_pool_residue(x, residue_mask)
        return self.output_norm(pooled)

class ModulatedGatedFusion(nn.Module):
    """Modulated gated fusion for sequence and structure branch outputs."""

    def __init__(self, dim: int):
        super().__init__()
        self.joint_mlp = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Linear(dim, dim * 2),
            nn.Sigmoid(),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, seq_feat: torch.Tensor, struct_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        joint_ctx = torch.cat([seq_feat, struct_feat], dim=-1)
        gates = self.joint_mlp(joint_ctx)
        gate_seq, gate_struct = torch.split(gates, seq_feat.size(-1), dim=-1)
        return self.norm1(seq_feat + seq_feat * gate_seq), self.norm2(struct_feat + struct_feat * gate_struct)


class AOPDMMGNet(nn.Module):
    """Dual-branch AOP-DMMG network for antioxidant peptide prediction."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
        num_classes: int = 2,
        peptide_max_len: int = 50,
        use_sequence_branch: bool = True,
        use_structure_branch: bool = True,
        use_dmmg_fusion: bool = True,
    ):
        super().__init__()
        if not use_dmmg_fusion:
            raise ValueError("AOP-DMMG mainline requires model.use_dmmg_fusion: true.")

        self.use_sequence_branch = bool(use_sequence_branch)
        self.use_structure_branch = bool(use_structure_branch)
        token_max_len = peptide_max_len + 1

        self.sequence_branch = SequenceBranch(
            vocab_size=vocab_size,
            d_model=embedding_dim,
            d_ff=embedding_dim * 2,
            n_layers=num_layers,
            n_heads=num_heads,
            dropout=dropout,
            token_max_len=token_max_len,
        )

        self.structural_model = StructuralGCN(
            max_atoms=15,
            atom_feature_dim=21,
            residue_dim=256,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.structural_linear = nn.Identity()

        self.fusion = ModulatedGatedFusion(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, num_classes),
        )

        if embedding_dim != hidden_dim:
            self.sequence_projection = nn.Linear(embedding_dim, hidden_dim)
        else:
            self.sequence_projection = nn.Identity()

    def forward(
        self,
        input_ids: torch.Tensor,
        structure_features: torch.Tensor,
        structure_adjs: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
        residue_mask: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        if device is not None:
            input_ids = input_ids.to(device)
            structure_features = structure_features.to(device)
            structure_adjs = structure_adjs.to(device)
            sequence_mask = sequence_mask.to(device) if sequence_mask is not None else None
            residue_mask = residue_mask.to(device) if residue_mask is not None else None

        seq_feat = self.sequence_projection(
            self.sequence_branch(input_ids, sequence_mask=sequence_mask)
        )

        struct_feat = self.structural_linear(
            self.structural_model(
                structure_features,
                structure_adjs,
                residue_mask=residue_mask,
            )
        )

        if not self.use_sequence_branch:
            seq_feat = torch.zeros_like(seq_feat)
        if not self.use_structure_branch:
            struct_feat = torch.zeros_like(struct_feat)

        fused_seq, fused_struct = self.fusion(seq_feat, struct_feat)
        return self.classifier(torch.cat([fused_seq, fused_struct], dim=1))

def build_model(config: dict, vocab_size: int) -> AOPDMMGNet:
    """Build AOP-DMMG from config values."""
    model_cfg = config["model"]
    data_cfg = config["data"]
    return AOPDMMGNet(
        vocab_size=vocab_size,
        embedding_dim=int(model_cfg["embedding_dim"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
        num_layers=int(model_cfg.get("num_layers", 2)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        dropout=float(model_cfg["dropout"]),
        num_classes=int(model_cfg["num_classes"]),
        peptide_max_len=int(data_cfg["max_len"]),
        use_sequence_branch=bool(model_cfg.get("use_sequence_branch", True)),
        use_structure_branch=bool(model_cfg.get("use_structure_branch", True)),
        use_dmmg_fusion=bool(model_cfg.get("use_dmmg_fusion", True)),
    )
