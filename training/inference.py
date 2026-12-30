"""Fixed-size inference on CUDA and HIP. Outputs are borrowed until the next replay."""

import sys

import torch
from torch import nn


class InferenceGraph(nn.Module):
    def __init__(self, model: nn.Module, capacity: int, *, policy_only: bool = False):
        super().__init__()
        self.model = model
        self.capacity = capacity
        self.policy_only = policy_only
        self.graph = None
        self.replays = 0

    def _capture(self, obs, mask_illegal):
        self.inputs = {
            k: torch.zeros((self.capacity, *v.shape[1:]), device=v.device, dtype=v.dtype)
            for k, v in obs.items()
        }
        self.inputs["active_seats"].fill_(2)
        if "action_mask" in self.inputs:
            self.inputs["action_mask"][:, 0] = 1
        stream = torch.cuda.Stream(device=obs["hero_hex"].device)
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.model(**self.inputs, mask_illegal=mask_illegal, policy_only=self.policy_only)
                if sys.platform == "win32":
                    stream.synchronize()
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = self.model(**self.inputs, mask_illegal=mask_illegal, policy_only=self.policy_only)
        self.mask_illegal = mask_illegal

    @torch.no_grad()
    def forward(self, *, action_mask=None, mask_illegal=True, return_aux=False, **obs):
        n = obs["hero_hex"].shape[0]
        if action_mask is not None:
            obs["action_mask"] = action_mask
        if n > self.capacity or return_aux:
            return self.model(**obs, mask_illegal=mask_illegal, return_aux=return_aux)
        with torch.cuda.device(obs["hero_hex"].device):
            if self.graph is None:
                self._capture(obs, mask_illegal)
            if self.inputs.keys() != obs.keys() or self.mask_illegal != mask_illegal:
                raise ValueError("inference graph signature changed")
            for k, value in obs.items():
                self.inputs[k][:n].copy_(value)
            self.graph.replay()
            self.replays += 1
            if sys.platform == "win32" and self.replays % 8 == 0:
                torch.cuda.current_stream(obs["hero_hex"].device).synchronize()
        return {k: v[:n] for k, v in self.outputs.items()}
