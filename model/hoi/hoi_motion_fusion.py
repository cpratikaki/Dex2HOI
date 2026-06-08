"""
HOI Motion Fusion Network

This model extends HOIModel to handle two-object sequences using cross-attention layers.
The key idea is to have two parallel streams (one for each object)
that communicate through cross-attention.

Architecture:
- Model A: Human + Object A features
- Model B: Human + Object B features
- Cross-attention layers allow the two streams to attend to each other
- Final fusion combines the outputs from both streams
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn, Tensor

import clip
from model.diffusion_planner.model.mdm import (
    InputProcess,
    OutputProcess,
    PositionalEncoding,
    TimestepEmbedder,
)
from model.hoi.hoi_model import SpatialEncoding, TransformEmbedding
from model.object_conditioning.object_encoder_bps import ObjectBPSEncoder
from model.object_conditioning.object_encoder_pointwise import (
    ObjectPointwiseEncoder,
    pyg_batch_to_torch_batch,
)


@dataclass
class TwoObjInterGenConfig:
    """Configuration for the two-object motion fusion network."""
    num_objects: int = 2
    obj_slot_size: int = 9  # 6 rot + 3 trans per object
    obj_a_slot: int = 0
    obj_b_slot: int = 1
    cross_attn_layers: int = 4  # Number of cross-attention layers
    x0_as_condition: bool = False  # If True, use x0 positions as additional conditioning
    # Optional hidden dim for input/output MLPs.  None = single linear (default).
    input_process_hidden_dim: Optional[int] = None
    # Which fusion module to use after the two decoder streams:
    #   "mlp"         – concat [A, B] → linear → GELU → linear  (default)
    #   "transformer" – treat A and B as 2 tokens, self-attend, average
    fusion_type: str = "mlp"
    # Number of attention heads for TransformerFusion.  Must divide base_feats.
    # Default 3 because base_feats = 65*6+3 = 393 (not divisible by 4).
    fusion_transformer_num_heads: int = 3


class CrossAttentionLayer(nn.Module):
    """
    Cross-attention layer that allows one stream to attend to another.

    Each stream first does self-attention, then cross-attention to the other stream,
    followed by a feed-forward network.
    """
    def __init__(
        self,
        latent_dim: int,
        num_heads: int,
        ff_size: int,
        dropout: float,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            latent_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.norm_self = nn.LayerNorm(latent_dim)

        # Cross-attention
        self.cross_attn = nn.MultiheadAttention(
            latent_dim, num_heads, dropout=dropout, batch_first=False
        )
        self.norm_cross_q = nn.LayerNorm(latent_dim)
        self.norm_cross_kv = nn.LayerNorm(latent_dim)

        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, ff_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_size, latent_dim),
        )
        self.norm_ffn = nn.LayerNorm(latent_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: Tensor,
        other: Tensor,
        key_padding_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Args:
            x: (seq_len, batch, latent_dim) - query stream
            other: (seq_len, batch, latent_dim) - key/value stream
            key_padding_mask: (batch, seq_len) - True for positions to ignore

        Returns:
            (seq_len, batch, latent_dim) - attended output
        """
        # Self-attention
        x_norm = self.norm_self(x)
        attn_out, _ = self.self_attn(
            x_norm, x_norm, x_norm,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(attn_out)

        # Cross-attention
        q = self.norm_cross_q(x)
        kv = self.norm_cross_kv(other)
        cross_out, _ = self.cross_attn(
            q, kv, kv,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.dropout(cross_out)

        # Feed-forward
        x = x + self.dropout(self.ffn(self.norm_ffn(x)))

        return x


class FeatureSplitter:
    """
    Utility to split/combine multi-object features.

    Input features are organized as: [base_features | obj1_features | obj2_features | ...]
    """
    def __init__(self, num_objects: int, obj_slot_size: int):
        self.num_objects = num_objects
        self.obj_slot_size = obj_slot_size

    def split_multi(self, x: Tensor):
        """
        Split multi-object features into base and per-object slots.

        Args:
            x: (batch, n_feats, 1, seq_len)

        Returns:
            base: (batch, base_feats, 1, seq_len)
            obj_slots: tuple of (batch, obj_slot_size, 1, seq_len)
        """
        if x.ndim != 4:
            raise ValueError(f"Expected x shape (B, F, 1, T), got {x.shape}")
        obj_total = self.num_objects * self.obj_slot_size
        if x.shape[1] < obj_total:
            raise ValueError(f"Feature dim {x.shape[1]} too small for {self.num_objects} object slots")
        base = x[:, :-obj_total, :, :]
        obj_all = x[:, -obj_total:, :, :]
        obj_slots = torch.split(obj_all, self.obj_slot_size, dim=1)
        return base, obj_slots

    def split_single(self, x: Tensor):
        """
        Split single-object features into base and object slot.

        Args:
            x: (batch, n_feats, 1, seq_len)

        Returns:
            base: (batch, base_feats, 1, seq_len)
            obj: (batch, obj_slot_size, 1, seq_len)
        """
        if x.ndim != 4:
            raise ValueError(f"Expected x shape (B, F, 1, T), got {x.shape}")
        if x.shape[1] < self.obj_slot_size:
            raise ValueError(f"Feature dim {x.shape[1]} too small for object slot")
        base = x[:, :-self.obj_slot_size, :, :]
        obj = x[:, -self.obj_slot_size:, :, :]
        return base, obj

    def build_single(self, base: Tensor, obj_slot: Tensor) -> Tensor:
        """Combine base features with single object slot."""
        return torch.cat([base, obj_slot], dim=1)

    def combine_multi(self, base: Tensor, obj_slots: list[Tensor]) -> Tensor:
        """Combine base features with multiple object slots."""
        return torch.cat([base, *obj_slots], dim=1)



class TransformerFusion(nn.Module):
    """
    Fuses two body-motion streams using multi-head self-attention over a 2-token sequence.

    At each timestep, stream A and stream B are treated as two tokens.  Self-attention
    learns a content-dependent mixture — the model can prefer stream A at some frames
    and stream B at others, with the attention weights providing interpretability.

    Contrast with the MLP fusion which blindly concatenates [A, B] and projects:
    here the weighting is input-dependent, making it easier to learn "pass A through
    when it is more confident, blend with B otherwise".

    Forward:
      1. Norm each stream independently.
      2. Stack as 2 tokens: (batch * seq_len, 2, base_feats).
      3. Multi-head self-attention across the 2 tokens.
      4. Average both output tokens → (batch * seq_len, base_feats).
      5. Reshape back → (batch, seq_len, base_feats).
      6. Residual: output + a + b  (symmetric, both streams contribute).
      7. Output LayerNorm.

    Constraint: base_feats must be divisible by num_heads.
    """

    def __init__(self, base_feats: int, dropout: float, num_heads: int = 4):
        super().__init__()
        self.norm_a = nn.LayerNorm(base_feats)
        self.norm_b = nn.LayerNorm(base_feats)
        self.attn = nn.MultiheadAttention(
            base_feats, num_heads, dropout=dropout, batch_first=True
        )
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(base_feats)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Args:
            a, b: (batch, seq_len, base_feats)
        Returns:
            (batch, seq_len, base_feats)
        """
        batch, seq_len, D = a.shape
        # Norm then stack as 2-token sequences, one per frame
        tokens = torch.stack([self.norm_a(a), self.norm_b(b)], dim=2)  # (B, T, 2, D)
        tokens = tokens.reshape(batch * seq_len, 2, D)                  # (B*T, 2, D)
        attn_out, _ = self.attn(tokens, tokens, tokens, need_weights=False)
        # Average both output tokens then reshape
        fused = self.drop(attn_out).mean(dim=1).reshape(batch, seq_len, D)
        return self.out_norm(fused + a + b)


class HOIMotionFusion(nn.Module):
    """
    Motion fusion network with cross-attention for two-object sequences.

    This model processes two object-human pairs in parallel streams that communicate
    through cross-attention layers.
    """

    def __init__(
        self,
        pred_len: int,
        context_len: int,
        n_feats_multi: int,
        num_layers: int,
        cond_mask_prob: float,
        config: Optional[TwoObjInterGenConfig] = None,
        obj_encoder_type: str = "pointwise",  # "pointwise" | "bps"
        bps_radius: float = 0.3,
    ):
        super().__init__()

        # Model hyperparameters
        self.latent_dim = 512
        self.num_heads = 4
        self.ff_size = 1024
        self.dropout = 0.1
        self.activation = "gelu"
        self.cond_mode = "text"

        self.pred_len = pred_len
        self.context_len = context_len
        self.total_len = pred_len + context_len
        self.cond_mask_prob = cond_mask_prob

        # Two-object configuration
        self.config = config or TwoObjInterGenConfig()
        self.splitter = FeatureSplitter(
            self.config.num_objects, self.config.obj_slot_size
        )

        # Calculate feature dimensions
        base_feats = n_feats_multi - (
            self.config.num_objects * self.config.obj_slot_size
        )
        self.base_feats = base_feats
        self.input_feats_single = base_feats + self.config.obj_slot_size

        # Input/output processing (per stream).
        # hidden_dim=None → single linear (default, backward-compatible).
        # hidden_dim=N   → two-layer MLP (input_feats → N → latent_dim) for
        #                   better Mixamo→SMPL alignment when warm-starting from GRAB.
        _hidden = self.config.input_process_hidden_dim
        self.input_process = InputProcess(
            data_rep="hml_vec",
            input_feats=self.input_feats_single,
            latent_dim=self.latent_dim,
            hidden_dim=_hidden,
        )
        self.output_process = OutputProcess(
            "hml_vec",
            self.input_feats_single,
            self.latent_dim,
            self.input_feats_single,
            1,
            hidden_dim=_hidden,
        )

        # Transformer decoder (shared by both streams)
        seqTransDecoderLayer = nn.TransformerDecoderLayer(
            d_model=self.latent_dim,
            nhead=self.num_heads,
            dim_feedforward=self.ff_size,
            dropout=self.dropout,
            activation=self.activation,
        )
        self.seqTransDecoder = nn.TransformerDecoder(
            seqTransDecoderLayer, num_layers=num_layers
        )

        # Positional encoding
        self.sequence_pos_encoder = PositionalEncoding(
            self.latent_dim, self.dropout, max_len=5000
        )

        # Timestep embedding
        self.embed_timestep = TimestepEmbedder(
            self.latent_dim, self.sequence_pos_encoder
        )

        # Text encoding — CLIP ViT-B/32 (frozen)
        clip_model, _ = clip.load("ViT-B/32", device="cpu", jit=False)
        clip.model.convert_weights(clip_model)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        self.clip_model = clip_model
        self.embed_text = nn.Linear(512, self.latent_dim)

        # Object encoding (shared by both objects)
        if obj_encoder_type == "bps":
            self.object_encoder = ObjectBPSEncoder(
                self.latent_dim,
                bps_radius=bps_radius,
            )
        else:
            self.object_encoder = ObjectPointwiseEncoder(self.latent_dim)
        self.spatial_encoding = SpatialEncoding()
        self.embed_obj = nn.Linear(
            self.latent_dim + self.spatial_encoding.output_dim(), self.latent_dim
        )

        # Initial transform embedding
        self.init_tfm_encoder = TransformEmbedding(self.latent_dim)

        # Type embeddings
        self.time_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))
        self.text_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))
        self.points_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))
        self.init_tfm_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))

        # Object-specific embeddings to distinguish streams
        self.obj_a_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))
        self.obj_b_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))

        # Cross-attention layers for inter-stream communication
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionLayer(
                latent_dim=self.latent_dim,
                num_heads=self.num_heads,
                ff_size=self.ff_size,
                dropout=self.dropout,
            )
            for _ in range(self.config.cross_attn_layers)
        ])

        # Fusion layer to combine outputs
        if self.config.fusion_type == "transformer":
            self.fusion_transformer = TransformerFusion(
                self.base_feats, self.dropout, self.config.fusion_transformer_num_heads
            )
        else:  # "mlp" (default)
            self.fusion_norm_a = nn.LayerNorm(self.base_feats)
            self.fusion_norm_b = nn.LayerNorm(self.base_feats)
            self.fusion_mlp = nn.Sequential(
                nn.Linear(self.base_feats * 2, self.base_feats * 2),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.base_feats * 2, self.base_feats),
            )
            self.fusion_out_norm = nn.LayerNorm(self.base_feats)

        if self.config.x0_as_condition:
            # Root x0 embedding: (3,) -> latent_dim
            self.embed_root_x0 = nn.Sequential(
                nn.Linear(3, self.latent_dim // 2),
                nn.GELU(),
                nn.Linear(self.latent_dim // 2, self.latent_dim),
            )
            # Object x0 embedding: (3,) -> latent_dim (per object)
            self.embed_obj_x0 = nn.Sequential(
                nn.Linear(3, self.latent_dim // 2),
                nn.GELU(),
                nn.Linear(self.latent_dim // 2, self.latent_dim),
            )
            # Type embedding for x0 conditions
            self.root_x0_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))
            self.obj_x0_type_embedding = nn.Parameter(0.1 * torch.randn(self.latent_dim))

    # Prefixes of parameters that were *not* transferred from the GRAB checkpoint
    # and therefore can be trained at a higher learning rate without risking
    # overwriting the GRAB latent space.
    _NEW_PARAM_PREFIXES = (
        "input_process.",
        "output_process.",
        "cross_attn_layers.",
        "fusion_norm_a.",
        "fusion_norm_b.",
        "fusion_mlp.",
        "fusion_out_norm.",
        "fusion_transformer.",
        "obj_a_embedding",
        "obj_b_embedding",
        "embed_root_x0.",
        "embed_obj_x0.",
        "root_x0_type_embedding",
        "obj_x0_type_embedding",
    )

    def parameters_wo_clip(self):
        """Return parameters excluding frozen CLIP (for optimizer)."""
        return [p for name, p in self.named_parameters() if not name.startswith("clip_model.")]

    def param_groups_with_lr_scale(self, base_lr: float, grab_lr_scale: float):
        """Return two AdamW param-group dicts: new intergen layers at *base_lr*,
        GRAB-transferred layers at *base_lr * grab_lr_scale*.

        Using grab_lr_scale < 1 (e.g. 0.1) preserves the GRAB priors while
        still allowing slow adaptation of the backbone.
        """
        new_params, grab_params = [], []
        for name, p in self.named_parameters():
            if name.startswith("clip_model."):
                continue  # never optimised
            is_new = any(name.startswith(pfx) for pfx in self._NEW_PARAM_PREFIXES)
            (new_params if is_new else grab_params).append(p)
        groups = [{"params": new_params, "lr": base_lr}]
        if grab_params:
            groups.append({"params": grab_params, "lr": base_lr * grab_lr_scale})
        return groups

    def encode_text(self, raw_text):
        device = next(self.clip_model.parameters()).device
        tokens = clip.tokenize(raw_text, truncate=True).to(device)
        enc_text = self.clip_model.encode_text(tokens).float().unsqueeze(0)  # (1, bs, 512)
        bs = enc_text.shape[1]
        mask_text = torch.zeros(bs, 1, dtype=torch.bool, device=device)
        return enc_text, mask_text

    def mask_cond(self, cond, force_mask=False):
        """Apply conditional masking for classifier-free guidance."""
        seq_len, bs, _ = cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        if self.training and self.cond_mask_prob > 0.0:
            mask = torch.bernoulli(
                torch.ones(bs, device=cond.device) * self.cond_mask_prob
            ).view(1, bs, 1)
            return cond * (1.0 - mask)
        return cond

    def _build_stream_y(self, y: Dict, obj_slot_idx: int) -> Dict:
        """
        Build conditioning dict for a single stream.

        Args:
            y: Full conditioning dict
            obj_slot_idx: Index of object slot to use

        Returns:
            Conditioning dict for single stream
        """
        stream_y = dict(y)

        # Split prefix if present
        if "prefix" in y:
            base, obj_slots = self.splitter.split_multi(y["prefix"])
            stream_y["prefix"] = self.splitter.build_single(base, obj_slots[obj_slot_idx])

        # Copy mask (both streams share the same temporal mask)
        if "mask" in y:
            stream_y["mask"] = y["mask"].clone()

        # Extract object-specific data
        if "obj_points_list" in y and obj_slot_idx < len(y["obj_points_list"]):
            stream_y["obj_points"] = y["obj_points_list"][obj_slot_idx]

        if "obj_emb_list" in y and obj_slot_idx < len(y["obj_emb_list"]):
            stream_y["obj_emb"] = y["obj_emb_list"][obj_slot_idx]

        # Extract object mask
        if "obj_mask" in y:
            obj_mask = y["obj_mask"]
            if isinstance(obj_mask, torch.Tensor) and obj_mask.ndim > 1:
                stream_y["obj_mask"] = obj_mask[:, obj_slot_idx]
            else:
                stream_y["obj_mask"] = obj_mask

        # Extract zero-HOI mask
        if "is_zero_hoi_mask_list" in y and obj_slot_idx < len(y["is_zero_hoi_mask_list"]):
            stream_y["is_zero_hoi_mask"] = y["is_zero_hoi_mask_list"][obj_slot_idx]

        # Extract x0 conditions for this stream's object
        if "root_x0" in y:
            stream_y["root_x0"] = y["root_x0"]  # (batch, 3) - shared for both streams
        if "obj_x0" in y:
            # obj_x0 is (batch, num_slots, 3), extract for this slot
            stream_y["obj_x0"] = y["obj_x0"][:, obj_slot_idx, :]  # (batch, 3)

        return stream_y

    def _prepare_stream(
        self,
        x: Tensor,
        timesteps: Tensor,
        y: Dict,
        obj_embedding: Tensor,
    ) -> tuple[Tensor, Optional[Tensor], Tensor, Tensor, int]:
        """
        Prepare a single stream up to (but not including) the decoder call.

        Returns:
            x_enc:      (seq_len, batch, latent_dim) positionally-encoded input
            frames_mask:(batch, seq_len) key-padding mask for x_enc (True = ignore)
            cond_emb:   (n_cond, batch, latent_dim) memory tokens
            cond_mask:  (batch, n_cond) key-padding mask for cond_emb
            prefix_len: number of context frames prepended to x_enc
        """
        bs = x.shape[0]

        # Concatenate prefix
        prefix_len = 0
        if "prefix" in y:
            prefix_len = y["prefix"].shape[-1]
            x = torch.cat([y["prefix"], x], dim=-1)

        # Input processing
        x = self.input_process(x)  # (seq_len, batch, latent_dim)
        seq_len = x.shape[0]
        x = self.sequence_pos_encoder(x)

        # Handle mask
        mask = y.get("mask")
        frames_mask = None
        if mask is not None:
            if prefix_len > 0:
                prefix_mask = torch.ones(
                    [bs, 1, 1, prefix_len],
                    dtype=mask.dtype,
                    device=mask.device,
                )
                full_mask = torch.cat([prefix_mask, mask], dim=-1)
            else:
                full_mask = mask
            frames_mask = full_mask[..., :seq_len].squeeze(1).squeeze(1)
            frames_mask = torch.logical_not(frames_mask).to(x.device)

        # Time embedding
        time_emb = self.embed_timestep(timesteps)  # (1, batch, latent_dim)
        time_emb = time_emb + self.time_type_embedding + obj_embedding

        # Text embedding (shared across streams)
        if "text_embed" in y:
            enc_text, mask_text = y["text_embed"]
        else:
            enc_text, mask_text = self.encode_text(y["text"])
        force_mask = y.get("text_uncond", False)
        enc_text = self.mask_cond(enc_text, force_mask=force_mask)
        text_emb = self.embed_text(enc_text)
        text_emb = text_emb + self.text_type_embedding

        # Object embedding
        disable_obj = y.get("disable_object_conditioning", False)
        if disable_obj:
            obj_emb = torch.zeros(
                1, bs, self.latent_dim, device=x.device, dtype=x.dtype
            )
            mask_obj = torch.ones((bs, 1), dtype=torch.bool, device=obj_emb.device)
        else:
            # Encode object points
            if "obj_emb" in y:
                cached = y["obj_emb"]
                if isinstance(cached, tuple):
                    obj_emb, points_xyz = cached
                else:
                    obj_emb = cached
                    points_xyz = None
            else:
                enc_out = self.object_encoder(y["obj_points"])
                if isinstance(enc_out, tuple):
                    obj_emb, points_xyz = enc_out  # BPS: basis_xyz as spatial positions
                else:
                    obj_emb = enc_out
                    points_xyz = None

            # Add spatial encoding
            if points_xyz is None and "obj_points" in y:
                points_xyz = pyg_batch_to_torch_batch(y["obj_points"], "pos")

            if points_xyz is not None:
                spatial_emb = self.spatial_encoding(points_xyz)
            else:
                spatial_emb = torch.zeros(
                    bs, obj_emb.shape[1],
                    self.spatial_encoding.output_dim(),
                    device=obj_emb.device, dtype=obj_emb.dtype,
                )

            obj_emb = torch.cat([obj_emb, spatial_emb], dim=-1)

            # Apply zero-HOI mask
            if "is_zero_hoi_mask" in y:
                obj_emb = obj_emb * y["is_zero_hoi_mask"].reshape(bs, 1, 1)

            obj_emb = obj_emb.permute(1, 0, 2)  # (n_points, batch, latent_dim)
            obj_emb = self.embed_obj(obj_emb)
            obj_emb = obj_emb + self.points_type_embedding

            # Object mask
            obj_mask = y.get("obj_mask")
            if obj_mask is None:
                mask_obj = torch.zeros(
                    (bs, obj_emb.shape[0]), dtype=torch.bool, device=obj_emb.device
                )
            else:
                if isinstance(obj_mask, torch.Tensor):
                    obj_mask = obj_mask.to(obj_emb.device).view(bs)
                mask_obj = ~obj_mask[:, None].expand(bs, obj_emb.shape[0])

        # Initial transform embedding
        init_tfm_emb = self.init_tfm_encoder(y["tfms_root_global"]).unsqueeze(0)
        init_tfm_emb = init_tfm_emb + self.init_tfm_type_embedding

        # x0 position embeddings (if x0_as_condition mode is enabled)
        x0_emb_list = []
        x0_mask_list = []
        if self.config.x0_as_condition:
            # Root x0 embedding
            if "root_x0" in y:
                root_x0 = y["root_x0"]  # (batch, 3)
                root_x0_emb = self.embed_root_x0(root_x0).unsqueeze(0)  # (1, batch, latent_dim)
                root_x0_emb = root_x0_emb + self.root_x0_type_embedding
                x0_emb_list.append(root_x0_emb)
                x0_mask_list.append(torch.zeros((bs, 1), dtype=torch.bool, device=root_x0_emb.device))

            # Object x0 embedding (for this stream's object)
            if "obj_x0" in y:
                obj_x0 = y["obj_x0"]  # (batch, 3) - already selected for this stream
                obj_x0_emb = self.embed_obj_x0(obj_x0).unsqueeze(0)  # (1, batch, latent_dim)
                obj_x0_emb = obj_x0_emb + self.obj_x0_type_embedding + obj_embedding
                x0_emb_list.append(obj_x0_emb)
                x0_mask_list.append(torch.zeros((bs, 1), dtype=torch.bool, device=obj_x0_emb.device))

        # Combine conditioning
        cond_parts = [time_emb, init_tfm_emb] + x0_emb_list + [obj_emb, text_emb]
        cond_emb = torch.cat(cond_parts, dim=0)
        mask_time = torch.zeros((bs, 1), dtype=torch.bool, device=cond_emb.device)
        mask_init_tfm = torch.zeros((bs, 1), dtype=torch.bool, device=cond_emb.device)
        mask_parts = [mask_time, mask_init_tfm] + x0_mask_list + [mask_obj, mask_text]
        cond_mask = torch.cat(mask_parts, dim=1)

        return x, frames_mask, cond_emb, cond_mask, prefix_len

    def _encode_stream(
        self,
        x: Tensor,
        timesteps: Tensor,
        y: Dict,
        obj_embedding: Tensor,
    ) -> tuple[Tensor, Optional[Tensor], Tensor]:
        """
        Encode a single stream (human + one object) through the full decoder.

        Args:
            x: (batch, n_feats, 1, seq_len) input features
            timesteps: (batch,) diffusion timesteps
            y: conditioning dict for this stream
            obj_embedding: Object-specific embedding (A or B)

        Returns:
            output: (seq_len, batch, latent_dim) encoded sequence
            frames_mask: (batch, seq_len) padding mask
            cond_emb: (n_cond_tokens, batch, latent_dim) conditioning
        """
        x_enc, frames_mask, cond_emb, cond_mask, prefix_len = self._prepare_stream(
            x, timesteps, y, obj_embedding
        )

        output = self.seqTransDecoder(
            tgt=x_enc,
            memory=cond_emb,
            memory_key_padding_mask=cond_mask,
            tgt_key_padding_mask=frames_mask,
        )

        # Remove prefix if present
        if prefix_len > 0:
            output = output[prefix_len:]
            if frames_mask is not None:
                frames_mask = frames_mask[:, prefix_len:]

        return output, frames_mask, cond_emb

    def forward(self, x: Tensor, timesteps: Tensor, y: Dict) -> Tensor:
        """
        Forward pass with cross-attention between two object streams.

        Args:
            x: (batch, n_feats_multi, 1, seq_len) input features
            timesteps: (batch,) diffusion timesteps
            y: conditioning dict with multi-object data

        Returns:
            (batch, n_feats_multi, 1, seq_len) predicted motion
        """
        # Split input into base and object features
        base, obj_slots = self.splitter.split_multi(x)
        if len(obj_slots) != self.config.num_objects:
            raise ValueError(
                f"Expected {self.config.num_objects} object slots, got {len(obj_slots)}"
            )

        # Build per-stream inputs
        obj_a_idx = self.config.obj_a_slot
        obj_b_idx = self.config.obj_b_slot

        x_a = self.splitter.build_single(base, obj_slots[obj_a_idx])
        x_b = self.splitter.build_single(base, obj_slots[obj_b_idx])

        y_a = self._build_stream_y(y, obj_a_idx)
        y_b = self._build_stream_y(y, obj_b_idx)

        # Encode both streams with interleaved cross-attention
        obj_a_emb = self.obj_a_embedding
        obj_b_emb = self.obj_b_embedding

        x_a_enc, mask_a, cond_a, cond_mask_a, prefix_len = self._prepare_stream(
            x_a, timesteps, y_a, obj_a_emb
        )
        x_b_enc, mask_b, cond_b, cond_mask_b, _ = self._prepare_stream(
            x_b, timesteps, y_b, obj_b_emb
        )
        mask = mask_a if mask_a is not None else mask_b
        n_cross = len(self.cross_attn_layers)
        h_a, h_b = x_a_enc, x_b_enc
        for i, dec_layer in enumerate(self.seqTransDecoder.layers):
            h_a = dec_layer(
                h_a, cond_a,
                tgt_key_padding_mask=mask_a,
                memory_key_padding_mask=cond_mask_a,
            )
            h_b = dec_layer(
                h_b, cond_b,
                tgt_key_padding_mask=mask_b,
                memory_key_padding_mask=cond_mask_b,
            )
            cl = self.cross_attn_layers[i % n_cross]
            h_a_new = cl(h_a, h_b, key_padding_mask=mask)
            h_b_new = cl(h_b, h_a, key_padding_mask=mask)
            h_a, h_b = h_a_new, h_b_new
        if self.seqTransDecoder.norm is not None:
            h_a = self.seqTransDecoder.norm(h_a)
            h_b = self.seqTransDecoder.norm(h_b)
        if prefix_len > 0:
            h_a = h_a[prefix_len:]
            h_b = h_b[prefix_len:]
            if mask_a is not None:
                mask_a = mask_a[:, prefix_len:]
            if mask_b is not None:
                mask_b = mask_b[:, prefix_len:]
            mask = mask_a if mask_a is not None else mask_b

        # Output processing
        out_a = self.output_process(h_a)  # (batch, n_feats_single, 1, seq_len)
        out_b = self.output_process(h_b)

        # Split into base and object parts
        base_a, obj_a = self.splitter.split_single(out_a)
        base_b, obj_b = self.splitter.split_single(out_b)

        # Fuse base features (human motion)
        # Convert to (batch, seq_len, feats) for fusion
        base_a_t = base_a.squeeze(2).transpose(1, 2)  # (batch, seq_len, base_feats)
        base_b_t = base_b.squeeze(2).transpose(1, 2)

        if self.config.fusion_type == "transformer":
            fused = self.fusion_transformer(base_a_t, base_b_t)
        else:  # "mlp"
            base_a_norm = self.fusion_norm_a(base_a_t)
            base_b_norm = self.fusion_norm_b(base_b_t)
            fused_in = torch.cat([base_a_norm, base_b_norm], dim=-1)
            fused = self.fusion_mlp(fused_in)
            fused = self.fusion_out_norm(fused + base_a_t + base_b_t)

        # Convert back to (batch, feats, 1, seq_len)
        fused_base = fused.transpose(1, 2).unsqueeze(2)

        # Combine fused base with object outputs
        out_slots = [None] * self.config.num_objects
        out_slots[obj_a_idx] = obj_a
        out_slots[obj_b_idx] = obj_b

        return self.splitter.combine_multi(fused_base, out_slots)

