"""Double-buffered evaluation of Rust Macro-PUCT games on one GPU."""

import numpy as np
import torch

from training.export_weights import load_hrm1_model
from training.fast_kernels import kernels, native_copy
from training.model import NUM_ACTIONS, SCORE_PMF_BINS
from training.train_ppo import _alloc_obs_np, _select_amp_dtype

_FLOATS = ("hero_hex", "card_feats", "opp_feats", "holes", "global_feats")
_BYTES = ("card_ids", "opp_card_ids", "side_idx", "active_seats")
_FIELDS = _alloc_obs_np(1)
_WIDTH = sum(_FIELDS[k].size for k in _FLOATS)
_IDS = sum(_FIELDS[k].size for k in _BYTES)
_RESULT = NUM_ACTIONS + 16


def _views(x, fields):
    columns = x.split([_FIELDS[k].size for k in fields], dim=1)
    return {k: v.view(len(x), *_FIELDS[k].shape[1:]) for k, v in zip(fields, columns)}


class _BatchGraph:
    def __init__(self, model, size, device, dtype):
        self.x = torch.zeros((size, _WIDTH), dtype=torch.float16, device=device)
        self.ids = torch.zeros((size, _IDS), dtype=torch.uint8, device=device)
        self.ids[:, -1] = 2
        self.bin_centers = torch.arange(
            20.0, 20.0 + 5.0 * SCORE_PMF_BINS, 5.0, device=device, dtype=torch.float32
        )
        table = model.fused_card_embed()

        def forward():
            x_in = self.x if dtype == torch.float16 else self.x.to(dtype)
            obs = {**_views(x_in, _FLOATS), **_views(self.ids, _BYTES)}
            # The search applies its canonical mask after inference.
            out = model(**obs, mask_illegal=False, fused_card_embed_override=table)
            exp_dec = (out["pmf_dec"].float().softmax(-1) * self.bin_centers).sum(-1)
            exp_aft = (out["pmf_after"].float().softmax(-1) * self.bin_centers).sum(-1)
            return torch.cat([
                out["policy_logits"], out["v_dec_win"], out["v_after_win"],
                exp_dec, exp_aft,
            ], 1).float()

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                forward()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.result = forward()
        self.table = table


class MacroSearchBatchRunner:
    """Rust fills each pinned slot only after its previous D2H event completes."""

    def __init__(
        self,
        weights: bytes,
        capacity: int,
        device: int | str | torch.device | None = None,
    ):
        if not 1 <= capacity <= 512:
            raise ValueError("GPU batch size must be between 1 and 512")
        self.capacity = capacity
        if device is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        elif isinstance(device, int):
            self.device = torch.device("cuda", device)
        else:
            dev = torch.device(device)
            self.device = (
                torch.device("cuda", torch.cuda.current_device())
                if dev.type == "cuda" and dev.index is None
                else dev
            )
        with torch.cuda.device(self.device):
            _, dtype, _ = _select_amp_dtype(self.device, True)
            self.dtype = dtype
            kernels(self.device, dtype)
            self.model = native_copy(load_hrm1_model(weights).to(self.device), dtype)
            self.graphs = {}
            self.streams = [torch.cuda.Stream(device=self.device) for _ in range(2)]
            for stream in self.streams:
                stream.wait_stream(torch.cuda.current_stream(self.device))
            self.slots = []
            for _ in range(2):
                x = torch.zeros((capacity, _WIDTH), dtype=torch.float16, pin_memory=True)
                ids = torch.zeros((capacity, _IDS), dtype=torch.uint8, pin_memory=True)
                ids[:, -1] = 2
                out = torch.zeros((capacity, _RESULT), dtype=torch.float32, pin_memory=True)
                self.slots.append((x, ids, out, torch.cuda.Event()))

    def acquire(self, index):
        x, ids, out, ready = self.slots[index]
        ready.synchronize()
        return x.numpy().view(np.uint16), ids.numpy(), out.numpy()

    @torch.no_grad()
    def submit(self, index, count):
        x, ids, out, ready = self.slots[index]
        size = min(self.capacity, max(32, (count + 63) // 64 * 64))
        key = index, size
        with torch.cuda.device(self.device), torch.cuda.stream(self.streams[index]):
            if key not in self.graphs:
                self.graphs[key] = _BatchGraph(self.model, size, self.device, self.dtype)
            batch = self.graphs[key]
            batch.x[:count].copy_(x[:count], non_blocking=True)
            batch.ids[:count].copy_(ids[:count], non_blocking=True)
            batch.graph.replay()
            out[:count].copy_(batch.result[:count], non_blocking=True)
            ready.record()
