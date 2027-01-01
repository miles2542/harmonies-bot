"""PyTorch HRM1 Hex-Spatial neural network matching `harmonies-core/src/nn.rs`."""

from __future__ import annotations

import math
from dataclasses import dataclass

import harmonies_py as hp
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_HEX_COUNT = 26
OBS_HEX_DIM = 56
OBS_CARD_SLOTS = 14
OBS_CARD_DIM = 24
OBS_CARD_VOCAB = 73
OBS_STATIC_CARD_PROPS_DIM = 22
OBS_OPP_COUNT = 3
OBS_OPP_ACTIVE_CARDS = 4
OBS_OPP_DIM = 48
OBS_HOLE_COUNT = 5
OBS_HOLE_DIM = 8
OBS_GLOBAL_DIM = 64
OBS_MODE_DIM = 12
NUM_ACTIONS = 283
MAX_PLAYERS = 4
SCORE_PMF_BINS = 40
ENTITY_TOKENS = OBS_CARD_SLOTS + OBS_HOLE_COUNT + OBS_OPP_COUNT  # 22
FILM_HID = 32
TRUNK_RES_BLOCKS = 2
MASKED_LOGIT = -1e9
LN_EPS = 1e-5

HEX_COUNTS: tuple[int, ...] = tuple(int(c) for c in hp.hex_counts())


@dataclass(frozen=True)
class Hrm1Config:
    d_hex: int
    hex_blocks: int
    d_card: int
    attn_layers: int
    attn_heads: int
    d_trunk: int
    d_v: int

    @property
    def trunk_in_dim(self) -> int:
        return 2 * self.d_hex + 4 * self.d_card + OBS_GLOBAL_DIM

    @property
    def d_head(self) -> int:
        assert self.d_card % self.attn_heads == 0
        return self.d_card // self.attn_heads

    @property
    def d_head_hex(self) -> int:
        assert self.d_hex % self.attn_heads == 0
        return self.d_hex // self.attn_heads


PRESETS: dict[str, Hrm1Config] = {
    "base": Hrm1Config(
        d_hex=96,
        hex_blocks=6,
        d_card=64,
        attn_layers=2,
        attn_heads=4,
        d_trunk=256,
        d_v=64,
    ),
    "medium": Hrm1Config(
        d_hex=128,
        hex_blocks=8,
        d_card=96,
        attn_layers=2,
        attn_heads=4,
        d_trunk=320,
        d_v=96,
    ),
    "large": Hrm1Config(
        d_hex=192,
        hex_blocks=10,
        d_card=128,
        attn_layers=3,
        attn_heads=8,
        d_trunk=512,
        d_v=128,
    ),
    "xlarge": Hrm1Config(
        d_hex=256,
        hex_blocks=12,
        d_card=160,
        attn_layers=4,
        attn_heads=8,
        d_trunk=640,
        d_v=160,
    ),
}


class HexResBlock(nn.Module):
    """KataGo-style hex residual block with 7-tap directional depthwise + global pool."""

    def __init__(self, d_hex: int) -> None:
        super().__init__()
        self.d_hex = d_hex
        self.ln = nn.LayerNorm(d_hex, eps=LN_EPS)
        self.dw_w = nn.Parameter(torch.empty(7, d_hex))
        nn.init.normal_(self.dw_w, mean=0.0, std=1.0 / math.sqrt(7.0))
        self.gp_proj = nn.Linear(2 * d_hex, d_hex)
        self.pw1 = nn.Linear(3 * d_hex, d_hex)
        self.pw2 = nn.Linear(d_hex, d_hex)

    def forward(
        self,
        x: torch.Tensor,
        active_mask: torch.Tensor,
        inactive_mask: torch.Tensor,
        active_inv_count: torch.Tensor,
        nb_flat_pad: torch.Tensor | None,
        side: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x: [B, 26, d_hex] (zero on inactive hexes)
        active_mask: [B, 26, 1] compute dtype (1.0 active, 0.0 inactive)
        inactive_mask: [B, 26, 1] bool (True for inactive hexes)
        active_inv_count: [B, 1] compute dtype (1.0 / active_hex_count)
        nb_flat_pad: [B, 156] long (0..25 valid neighbors, 26 = zero-padded absent slot)
        """
        if side is not None:
            from training.fast_kernels import add_bcast_silu, hex_pre_pw1

            cat, pool, *_ = hex_pre_pw1(x, self.ln.weight, self.ln.bias, self.dw_w, side)
            u = add_bcast_silu(self.pw1(cat.to(x.dtype)), self.gp_proj(pool.to(x.dtype)).float())
            return (x + self.pw2(u)) * active_mask

        assert nb_flat_pad is not None
        b, h_cnt, d = x.shape
        y = self.ln(x).to(x.dtype) * active_mask  # [B, 26, d]

        # Global pool (mean + max over active hexes)
        gp_mean = y.sum(dim=1) * active_inv_count  # [B, d]
        y_for_max = y.masked_fill(inactive_mask, float("-inf"))
        gp_max = y_for_max.max(dim=1).values  # [B, d]
        gp = self.gp_proj(torch.cat([gp_mean, gp_max], dim=-1))  # [B, d]

        # Gather 6 neighbors via zero-padded row 26: [B, 26, 6, d]
        y_pad = F.pad(y, (0, 0, 0, 1))
        gathered = torch.gather(
            y_pad,
            dim=1,
            index=nb_flat_pad.unsqueeze(-1).expand(-1, -1, d),
        ).view(b, h_cnt, 6, d)

        dw_w = self.dw_w.to(y.dtype)
        nb_sum = gathered.sum(dim=2)  # [B, 26, d]
        dw = y * dw_w[0].view(1, 1, d) + (
            gathered * dw_w[1:].view(1, 1, 6, d)
        ).sum(dim=2)

        cat = torch.cat([y, nb_sum, dw], dim=-1)  # [B, 26, 3*d]
        u = F.silu(self.pw1(cat) + gp.unsqueeze(1))
        out = self.pw2(u)
        return (x + out) * active_mask


def _attention(q, k, v, attn_mask):
    # ROCm math SDPA otherwise materializes FP32 copies of every projected token.
    backend = torch.backends.cuda
    if (q.is_cuda and torch.version.hip and q.dtype == torch.float16
            and not torch.is_autocast_enabled() and not torch.compiler.is_compiling()
            and hasattr(backend, "allow_fp16_bf16_reduction_math_sdp")
            and not backend.fp16_bf16_reduction_math_sdp_allowed()):
        backend.allow_fp16_bf16_reduction_math_sdp(True)
        try:
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        finally:
            backend.allow_fp16_bf16_reduction_math_sdp(False)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


class CrossAttnBlock(nn.Module):
    """Single-layer pre-norm hex-to-card cross-attention + SiLU FFN."""

    def __init__(self, d_card: int, d_hex: int, attn_heads: int) -> None:
        super().__init__()
        self.d_card = d_card
        self.attn_heads = attn_heads
        self.d_head = d_card // attn_heads
        self.q_ln = nn.LayerNorm(d_card, eps=LN_EPS)
        self.kv_ln = nn.LayerNorm(d_hex, eps=LN_EPS)
        self.q_proj = nn.Linear(d_card, d_card)
        self.kv_proj = nn.Linear(d_hex, 2 * d_card)
        self.out_proj = nn.Linear(d_card, d_card)
        self.ffn_ln = nn.LayerNorm(d_card, eps=LN_EPS)
        self.ffn1 = nn.Linear(d_card, 2 * d_card)
        self.ffn2 = nn.Linear(2 * d_card, d_card)

    def forward(
        self,
        cards: torch.Tensor,
        hex_emb: torch.Tensor,
        hex_active_bool: torch.Tensor,
    ) -> torch.Tensor:
        """
        cards: [B, 14, d_card]
        hex_emb: [B, 26, d_hex]
        hex_active_bool: [B, 26] bool (True for active hexes)
        """
        b, n_q, dc = cards.shape
        n_k = hex_emb.shape[1]
        nh = self.attn_heads
        dh = self.d_head

        q = self.q_proj(self.q_ln(cards)).view(b, n_q, nh, dh).transpose(1, 2)
        kv = self.kv_proj(self.kv_ln(hex_emb))
        k, v = kv.split(dc, dim=-1)
        k = k.view(b, n_k, nh, dh).transpose(1, 2)
        v = v.view(b, n_k, nh, dh).transpose(1, 2)

        ctx = (
            _attention(
                q, k, v, attn_mask=hex_active_bool[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(b, n_q, dc)
        )
        cards = cards + self.out_proj(ctx)

        h = F.silu(self.ffn1(self.ffn_ln(cards)))
        cards = cards + self.ffn2(h)
        return cards


class SelfAttnLayer(nn.Module):
    """Pre-norm multi-head self-attention + SiLU FFN over 22 entity tokens."""

    def __init__(self, d_card: int, attn_heads: int) -> None:
        super().__init__()
        self.d_card = d_card
        self.attn_heads = attn_heads
        self.d_head = d_card // attn_heads
        self.ln1 = nn.LayerNorm(d_card, eps=LN_EPS)
        self.qkv_proj = nn.Linear(d_card, 3 * d_card)
        self.out_proj = nn.Linear(d_card, d_card)
        self.ln2 = nn.LayerNorm(d_card, eps=LN_EPS)
        self.ffn1 = nn.Linear(d_card, 2 * d_card)
        self.ffn2 = nn.Linear(2 * d_card, d_card)

    def forward(self, x: torch.Tensor, key_present: torch.Tensor) -> torch.Tensor:
        """
        x: [B, 22, d_card]
        key_present: [B, 22] bool
        """
        b, n, dc = x.shape
        nh = self.attn_heads
        dh = self.d_head

        qkv = self.qkv_proj(self.ln1(x))
        q, k, v = qkv.split(dc, dim=-1)
        q = q.view(b, n, nh, dh).transpose(1, 2)
        k = k.view(b, n, nh, dh).transpose(1, 2)
        v = v.view(b, n, nh, dh).transpose(1, 2)

        ctx = (
            _attention(
                q, k, v, attn_mask=key_present[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(b, n, dc)
        )
        x = x + self.out_proj(ctx)

        h = F.silu(self.ffn1(self.ln2(x)))
        x = x + self.ffn2(h)
        return x


class ReverseCrossAttnBlock(nn.Module):
    """Single-layer pre-norm entity-to-hex cross-attention + SiLU FFN (HRM1 v2)."""

    def __init__(self, d_hex: int, d_card: int, attn_heads: int) -> None:
        super().__init__()
        self.d_hex = d_hex
        self.attn_heads = attn_heads
        self.d_head = d_hex // attn_heads
        self.q_ln = nn.LayerNorm(d_hex, eps=LN_EPS)
        self.kv_ln = nn.LayerNorm(d_card, eps=LN_EPS)
        self.q_proj = nn.Linear(d_hex, d_hex)
        self.kv_proj = nn.Linear(d_card, 2 * d_hex)
        self.out_proj = nn.Linear(d_hex, d_hex)
        self.ffn_ln = nn.LayerNorm(d_hex, eps=LN_EPS)
        self.ffn1 = nn.Linear(d_hex, 2 * d_hex)
        self.ffn2 = nn.Linear(2 * d_hex, d_hex)

    def forward(
        self,
        hex_emb: torch.Tensor,
        ent: torch.Tensor,
        key_present: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        hex_emb: [B, 26, d_hex] (zero on inactive hexes)
        ent: [B, 22, d_card] (post self-attention entity tokens)
        key_present: [B, 22] bool (True for present entity tokens)
        active_mask: [B, 26, 1] compute dtype (1.0 active, 0.0 inactive)
        """
        b, n_q, dh = hex_emb.shape
        n_k = ent.shape[1]
        nh = self.attn_heads
        d_head = self.d_head

        q = self.q_proj(self.q_ln(hex_emb)).view(b, n_q, nh, d_head).transpose(1, 2)
        kv = self.kv_proj(self.kv_ln(ent))
        k, v = kv.split(dh, dim=-1)
        k = k.view(b, n_k, nh, d_head).transpose(1, 2)
        v = v.view(b, n_k, nh, d_head).transpose(1, 2)

        ctx = (
            _attention(
                q, k, v, attn_mask=key_present[:, None, None, :]
            )
            .transpose(1, 2)
            .reshape(b, n_q, dh)
        )
        hex_emb = (hex_emb + self.out_proj(ctx)) * active_mask

        h = F.silu(self.ffn1(self.ffn_ln(hex_emb)))
        hex_emb = (hex_emb + self.ffn2(h)) * active_mask
        return hex_emb


class TrunkResBlock(nn.Module):
    def __init__(self, d_trunk: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_trunk, eps=LN_EPS)
        self.fc1 = nn.Linear(d_trunk, d_trunk)
        self.fc2 = nn.Linear(d_trunk, d_trunk)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.silu(self.fc1(self.ln(x))))


class ValueHead(nn.Module):
    def __init__(self, d_card: int, d_trunk: int, d_v: int) -> None:
        super().__init__()
        self.seat_proj = nn.Linear(d_card, d_v)
        self.glob_proj = nn.Linear(d_trunk, d_v)
        self.win_out = nn.Linear(d_v, 1)
        self.pmf_out = nn.Linear(d_v, SCORE_PMF_BINS)

    def forward(
        self, seat_tok: torch.Tensor, g_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        seat_tok: [B, 4, d_card]
        g_emb: [B, d_trunk]
        Returns: (win_logits [B, 4], pmf_logits [B, 4, 40], hidden u [B, 4, d_v])
        """
        u = F.silu(self.seat_proj(seat_tok) + self.glob_proj(g_emb).unsqueeze(1))
        win = self.win_out(u).squeeze(-1)
        pmf = self.pmf_out(u)
        return win, pmf, u


class HarmoniesNet(nn.Module):
    """HRM1 Hex-Spatial Neural Network with training-only auxiliary heads."""

    use_fast_kernels = False

    def __init__(self, cfg: Hrm1Config | str = "base") -> None:
        super().__init__()
        if isinstance(cfg, str):
            cfg = PRESETS[cfg]
        self.cfg = cfg

        dh = cfg.d_hex
        dc = cfg.d_card
        dt = cfg.d_trunk
        dv = cfg.d_v

        # Static tables from Rust single source of truth
        static_props = torch.from_numpy(hp.static_card_props_v1().copy())  # [73, 22] f32
        self.register_buffer("static_card_props", static_props)

        vocab_mask = torch.ones(OBS_CARD_VOCAB, 1, dtype=torch.float32)
        vocab_mask[0, 0] = 0.0
        self.register_buffer("card_vocab_mask", vocab_mask)

        nb_raw = torch.from_numpy(hp.neighbors_table().copy()).long()  # [4, 26, 6]
        nb_valid = (nb_raw >= 0).float().unsqueeze(-1)  # [4, 26, 6, 1]
        nb_clamped = nb_raw.clamp(min=0, max=OBS_HEX_COUNT - 1)
        self.register_buffer("nb_table_idx", nb_clamped)
        self.register_buffer("nb_table_valid", nb_valid)

        # Non-persistent precomputed tables keep strict=True checkpoint compatibility.
        nb_pad = torch.where(
            nb_raw >= 0, nb_raw, torch.full_like(nb_raw, OBS_HEX_COUNT)
        )
        self.register_buffer(
            "nb_table_flat_pad",
            nb_pad.reshape(4, OBS_HEX_COUNT * 6),
            persistent=False,
        )

        active_mask_table = torch.zeros(4, OBS_HEX_COUNT, 1, dtype=torch.float32)
        active_count_table = torch.zeros(4, 1, 1, dtype=torch.float32)
        active_inv_count_table = torch.zeros(4, 1, dtype=torch.float32)
        for s_idx, cnt in enumerate(HEX_COUNTS):
            active_mask_table[s_idx, :cnt, 0] = 1.0
            active_count_table[s_idx, 0, 0] = float(cnt)
            active_inv_count_table[s_idx, 0] = 1.0 / float(cnt)
        self.register_buffer("hex_active_mask_table", active_mask_table)
        self.register_buffer("hex_active_count_table", active_count_table)
        self.register_buffer(
            "hex_inactive_mask_table", active_mask_table < 0.5, persistent=False
        )
        self.register_buffer(
            "hex_active_inv_count_table", active_inv_count_table, persistent=False
        )
        self.register_buffer(
            "opp_idx_plus1",
            torch.arange(1, OBS_OPP_COUNT + 1, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )
        self.register_buffer(
            "hole_present_one",
            torch.ones(1, OBS_HOLE_COUNT, dtype=torch.bool),
            persistent=False,
        )

        # 1. FiLM mode conditioning
        self.film_fc1 = nn.Linear(OBS_MODE_DIM, FILM_HID)
        self.film_hex = nn.Linear(FILM_HID, 2 * dh)
        self.film_trunk = nn.Linear(FILM_HID, 2 * dt)

        # 2. Hex-Spatial trunk
        self.hex_stem = nn.Linear(OBS_HEX_DIM, dh)
        self.hex_blocks = nn.ModuleList([HexResBlock(dh) for _ in range(cfg.hex_blocks)])
        self.hex_final_ln = nn.LayerNorm(dh, eps=LN_EPS)

        # 3. Card embedding (fused on export into [73, d_card])
        self.card_id_emb = nn.Embedding(OBS_CARD_VOCAB, dc)
        self.static_prop_proj = nn.Linear(OBS_STATIC_CARD_PROPS_DIM, dc)

        # 3a. Card tokenizer
        self.card_fc1 = nn.Linear(dc + OBS_CARD_DIM, dc)
        self.card_ln1 = nn.LayerNorm(dc, eps=LN_EPS)
        self.card_fc2 = nn.Linear(dc, dc)
        self.card_ln2 = nn.LayerNorm(dc, eps=LN_EPS)
        self.card_pos = nn.Parameter(torch.empty(OBS_CARD_SLOTS, dc))
        nn.init.normal_(self.card_pos, mean=0.0, std=0.02)

        # 3b. Hole tokenizer
        self.hole_fc1 = nn.Linear(OBS_HOLE_DIM, dc)
        self.hole_ln1 = nn.LayerNorm(dc, eps=LN_EPS)
        self.hole_fc2 = nn.Linear(dc, dc)
        self.hole_ln2 = nn.LayerNorm(dc, eps=LN_EPS)
        self.hole_pos = nn.Parameter(torch.empty(OBS_HOLE_COUNT, dc))
        nn.init.normal_(self.hole_pos, mean=0.0, std=0.02)

        # 3c. Opponent tokenizer
        self.opp_fc1 = nn.Linear(dc + OBS_OPP_DIM, dc)
        self.opp_ln1 = nn.LayerNorm(dc, eps=LN_EPS)
        self.opp_fc2 = nn.Linear(dc, dc)
        self.opp_ln2 = nn.LayerNorm(dc, eps=LN_EPS)

        # 4. Hex-to-Card Cross-Attention
        self.cross_attn = CrossAttnBlock(dc, dh, cfg.attn_heads)

        # 5. Entity Self-Attention
        self.self_attn = nn.ModuleList(
            [SelfAttnLayer(dc, cfg.attn_heads) for _ in range(cfg.attn_layers)]
        )

        # 5b. Bidirectional Entity-to-Hex Reverse Cross-Attention (HRM1 v2)
        self.rev_cross_attn = ReverseCrossAttnBlock(dh, dc, cfg.attn_heads)

        # 6. Global Trunk
        self.trunk_in = nn.Linear(cfg.trunk_in_dim, dt)
        self.trunk_in_ln = nn.LayerNorm(dt, eps=LN_EPS)
        self.trunk_blocks = nn.ModuleList(
            [TrunkResBlock(dt) for _ in range(TRUNK_RES_BLOCKS)]
        )
        self.trunk_final_ln = nn.LayerNorm(dt, eps=LN_EPS)

        # 7. Spatial-Factored 283-Action Policy Head
        self.pol_choose_spirit = nn.Linear(dc + dt, 1)
        self.pol_pick_group = nn.Linear(dc + dt, 1)
        self.pol_draft_river = nn.Linear(dc + dt, 1)
        self.pol_draft_sanctuary = nn.Linear(dc + dt, 1)
        self.pol_place_hex = nn.Linear(dh, dh)
        self.pol_place_glob = nn.Linear(dt, dh)
        self.pol_place_out = nn.Linear(dh, 6)
        self.pol_settle_q = nn.Linear(dc, dv)
        self.pol_settle_k = nn.Linear(dh, dv)
        self.pol_settle_bias = nn.Parameter(torch.zeros(1))
        self.pol_store_sanc = nn.Linear(dc + dt, 1)
        self.pol_end_turn = nn.Linear(dt, 1)
        self.pol_solo_discard = nn.Linear(dc + dt, 1)

        # 8. Dual Decision / Afterstate Value & Score-PMF Heads
        self.val_hero_proj = nn.Linear(dt, dc)
        self.v_dec = ValueHead(dc, dt, dv)
        self.v_after = ValueHead(dc, dt, dv)

        # 9. Training-only Auxiliary Heads (NOT exported in HRM1 binary)
        self.aux_cat_scores = nn.Linear(dv, 9)
        self.aux_final_cubes = nn.Linear(dv, 1)
        self.aux_turns_left = nn.Linear(dt, 1)

    def fused_card_embed(self) -> torch.Tensor:
        """Compute fused `[73, d_card]` card embedding table with row 0 strictly zero."""
        raw = self.card_id_emb.weight + self.static_prop_proj(self.static_card_props)
        return raw * self.card_vocab_mask

    @staticmethod
    def _mean_present(tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        tokens: [B, M, D]
        mask: [B, M] bool or float
        Returns: [B, D] (zeros when count == 0)
        """
        m = mask.to(tokens.dtype).unsqueeze(-1)
        summed = (tokens * m).sum(dim=1)
        cnt = m.sum(dim=1).clamp(min=1.0)
        return summed / cnt

    def forward(
        self,
        hero_hex: torch.Tensor,
        card_ids: torch.Tensor,
        card_feats: torch.Tensor,
        opp_card_ids: torch.Tensor,
        opp_feats: torch.Tensor,
        holes: torch.Tensor,
        global_feats: torch.Tensor,
        side_idx: torch.Tensor,
        active_seats: torch.Tensor,
        action_mask: torch.Tensor | None = None,
        *,
        mask_illegal: bool = True,
        return_aux: bool = False,
        fused_card_embed_override: torch.Tensor | None = None,
        policy_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        b = hero_hex.shape[0]
        dh = self.cfg.d_hex
        dt = self.cfg.d_trunk
        dv = self.cfg.d_v

        side_l = side_idx.long().clamp(0, 3)
        if self.use_fast_kernels:
            dtype = self.hex_stem.weight.dtype
            hero_hex = hero_hex.to(dtype)
            card_feats = card_feats.to(dtype)
            opp_feats = opp_feats.to(dtype)
            holes = holes.to(dtype)
            global_feats = global_feats.to(dtype)

        # 1. FiLM mode conditioning
        film_h = F.silu(self.film_fc1(global_feats[:, :OBS_MODE_DIM]))
        film_hex = self.film_hex(film_h)  # [B, 2*dh]
        gamma_hex, beta_hex = film_hex.split(dh, dim=-1)
        film_trunk = self.film_trunk(film_h)  # [B, 2*dt]
        gamma_trunk, beta_trunk = film_trunk.split(dt, dim=-1)

        # 2. Hex-Spatial stem + FiLM + HexResBlocks + final LN
        hex_x = self.hex_stem(hero_hex)
        compute_dtype = hex_x.dtype
        active_mask = self.hex_active_mask_table[side_l].to(compute_dtype)  # [B, 26, 1]
        inactive_mask = self.hex_inactive_mask_table[side_l]  # [B, 26, 1] bool
        active_inv_count = self.hex_active_inv_count_table[side_l].to(compute_dtype)  # [B, 1]
        hex_active_bool = ~inactive_mask.squeeze(-1)  # [B, 26]
        side = side_l.to(torch.uint8).contiguous() if self.use_fast_kernels else None
        nb_flat_pad = self.nb_table_flat_pad[side_l] if side is None else None

        hex_x = ((1.0 + gamma_hex.unsqueeze(1)) * hex_x + beta_hex.unsqueeze(1)) * active_mask
        for blk in self.hex_blocks:
            hex_x = blk(hex_x, active_mask, inactive_mask, active_inv_count, nb_flat_pad, side)
        hex_x = self.hex_final_ln(hex_x).to(compute_dtype) * active_mask

        # 3. Entity tokenizers
        card_table = (
            fused_card_embed_override
            if fused_card_embed_override is not None
            else self.fused_card_embed()
        )

        # 3a. Card tokens (14)
        c_ids = card_ids.long().clamp(0, OBS_CARD_VOCAB - 1)
        c_emb = F.embedding(c_ids, card_table)  # [B, 14, dc]
        c_tok = F.silu(self.card_ln1(self.card_fc1(torch.cat([c_emb, card_feats], dim=-1))))
        c_tok = self.card_ln2(self.card_fc2(c_tok)) + self.card_pos.unsqueeze(0)

        # 3b. Hole tokens (5)
        h_tok = F.silu(self.hole_ln1(self.hole_fc1(holes)))
        h_tok = self.hole_ln2(self.hole_fc2(h_tok)) + self.hole_pos.unsqueeze(0)

        # 3c. Opponent tokens (3)
        o_ids = opp_card_ids.long().clamp(0, OBS_CARD_VOCAB - 1)  # [B, 3, 4]
        o_emb_all = F.embedding(o_ids, card_table)  # [B, 3, 4, dc]
        o_valid = (o_ids != 0).to(o_emb_all.dtype).unsqueeze(-1)  # [B, 3, 4, 1]
        o_emb = (o_emb_all * o_valid).sum(dim=2) / o_valid.sum(dim=2).clamp(min=1.0)
        o_tok = F.silu(self.opp_ln1(self.opp_fc1(torch.cat([o_emb, opp_feats], dim=-1))))
        o_tok = self.opp_ln2(self.opp_fc2(o_tok))

        # 4. Hex-to-Card Cross-Attention
        c_tok = self.cross_attn(c_tok, hex_x, hex_active_bool)

        # 5. Entity Self-Attention over 22 tokens
        ent = torch.cat([c_tok, h_tok, o_tok], dim=1)  # [B, 22, dc]
        card_present = c_ids != 0  # [B, 14]
        hole_present = self.hole_present_one.expand(b, -1)  # [B, 5]
        opp_present = self.opp_idx_plus1 < active_seats.long().unsqueeze(1)  # [B, 3]
        key_present = torch.cat([card_present, hole_present, opp_present], dim=1)  # [B, 22]

        for layer in self.self_attn:
            ent = layer(ent, key_present)

        # 5b. Bidirectional Entity-to-Hex Reverse Cross-Attention + updated hex_pool
        hex_x = self.rev_cross_attn(hex_x, ent, key_present, active_mask)
        hex_mean = hex_x.sum(dim=1) * active_inv_count
        hex_max = hex_x.masked_fill(inactive_mask, float("-inf")).max(dim=1).values
        hex_pool = torch.cat([hex_mean, hex_max], dim=-1)  # [B, 2*dh]

        c_out = ent[:, :OBS_CARD_SLOTS, :]
        h_out = ent[:, OBS_CARD_SLOTS : OBS_CARD_SLOTS + OBS_HOLE_COUNT, :]
        o_out = ent[:, OBS_CARD_SLOTS + OBS_HOLE_COUNT :, :]

        # 6. Global Trunk
        p_active = self._mean_present(c_out[:, 0:4, :], card_present[:, 0:4])
        p_river = self._mean_present(c_out[:, 4:12, :], card_present[:, 4:12])
        p_holes = self._mean_present(h_out, holes[:, :, 6] > 0.5)
        p_opps = self._mean_present(o_out, opp_present)

        trunk_cat = torch.cat(
            [hex_pool, p_active, p_river, p_holes, p_opps, global_feats], dim=-1
        )
        g = self.trunk_in_ln(self.trunk_in(trunk_cat))
        g = F.silu((1.0 + gamma_trunk) * g + beta_trunk)
        for blk in self.trunk_blocks:
            g = blk(g)
        g_emb = self.trunk_final_ln(g)  # [B, dt]

        # 7. Spatial-Factored 283-Action Policy Head
        def _tok_glob_head(head: nn.Linear, toks: torch.Tensor) -> torch.Tensor:
            dc_dim = toks.shape[-1]
            return F.linear(toks, head.weight[:, :dc_dim]).squeeze(-1) + F.linear(
                g_emb, head.weight[:, dc_dim:], head.bias
            )

        l_choose_spirit = _tok_glob_head(self.pol_choose_spirit, c_out[:, 12:14, :])  # [B, 2]
        l_pick_group = _tok_glob_head(self.pol_pick_group, h_out)  # [B, 5]
        l_draft_river = _tok_glob_head(self.pol_draft_river, c_out[:, 4:9, :])  # [B, 5]
        l_draft_sanc = _tok_glob_head(self.pol_draft_sanctuary, c_out[:, 9:12, :])  # [B, 3]

        if self.use_fast_kernels:
            from training.fast_kernels import add_bcast_silu

            place_h = add_bcast_silu(self.pol_place_hex(hex_x), self.pol_place_glob(g_emb).float())
        else:
            place_h = F.silu(self.pol_place_hex(hex_x) + self.pol_place_glob(g_emb).unsqueeze(1))
        # [B, 26, 6] -> transpose to [B, 6, 26] -> flatten [B, 156]
        l_place = self.pol_place_out(place_h).transpose(1, 2).reshape(b, 6 * OBS_HEX_COUNT)

        sq = self.pol_settle_q(c_out[:, 0:4, :])  # [B, 4, dv]
        sk = self.pol_settle_k(hex_x)  # [B, 26, dv]
        l_settle = (
            torch.matmul(sq, sk.transpose(-2, -1)) / math.sqrt(dv) + self.pol_settle_bias
        ).reshape(b, 4 * OBS_HEX_COUNT)  # [B, 104]

        l_store_sanc = _tok_glob_head(self.pol_store_sanc, c_out[:, 0:4, :])  # [B, 4]
        l_end_turn = self.pol_end_turn(g_emb)  # [B, 1]
        l_solo_discard = _tok_glob_head(self.pol_solo_discard, c_out[:, 4:7, :])  # [B, 3]

        policy_logits = torch.cat(
            [
                l_choose_spirit,
                l_pick_group,
                l_draft_river,
                l_draft_sanc,
                l_place,
                l_settle,
                l_store_sanc,
                l_end_turn,
                l_solo_discard,
            ],
            dim=-1,
        )  # [B, 283]

        if mask_illegal and action_mask is not None:
            policy_logits = policy_logits.to(torch.float32).masked_fill(
                action_mask == 0, MASKED_LOGIT
            )

        if policy_only:
            return {"policy_logits": policy_logits}

        # 8. Dual Decision / Afterstate Value & Score-PMF Heads
        hero_seat_tok = self.val_hero_proj(g_emb).unsqueeze(1)  # [B, 1, dc]
        seat_tok = torch.cat([hero_seat_tok, o_out], dim=1)  # [B, 4, dc]
        v_dec_win, pmf_dec, u_dec = self.v_dec(seat_tok, g_emb)
        v_after_win, pmf_after, _ = self.v_after(seat_tok, g_emb)

        out: dict[str, torch.Tensor] = {
            "policy_logits": policy_logits,
            "v_dec_win": v_dec_win,
            "pmf_dec": pmf_dec,
            "v_after_win": v_after_win,
            "pmf_after": pmf_after,
        }

        if return_aux:
            out["aux_cat_scores"] = self.aux_cat_scores(u_dec)  # [B, 4, 9]
            out["aux_final_cubes"] = self.aux_final_cubes(u_dec).squeeze(-1)  # [B, 4]
            out["aux_turns_left"] = self.aux_turns_left(g_emb).squeeze(-1)  # [B]

        return out
