from types import SimpleNamespace

import pytest
import torch

from training.inference import InferenceGraph
from training.model import HarmoniesNet
from training.tests.test_hrm1_parity import _sample_diverse_batch
from training.train_ppo import _can_compile, _select_amp_dtype


def test_rdna2_does_not_use_emulated_bf16(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "10.2")
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(gcnArchName="gfx1031:xnack-"))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    monkeypatch.setattr("sys.platform", "win32")
    device = torch.device("cuda")
    assert _select_amp_dtype(device, True) == (True, torch.float16, True)
    assert not _can_compile(device, True)


@torch.no_grad()
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_invalid_observation_indices(device):
    model = HarmoniesNet().to(device).eval()
    obs = {k: torch.as_tensor(v, device=device) for k, v in _sample_diverse_batch(8).items()}
    for k in ("card_ids", "opp_card_ids"):
        obs[k].fill_(255)
    obs["side_idx"].fill_(99)
    bad = model(**obs)
    obs["card_ids"].fill_(72)
    obs["opp_card_ids"].fill_(72)
    obs["side_idx"].fill_(3)
    expected = model(**obs)
    for key in expected:
        torch.testing.assert_close(bad[key], expected[key])
    if device == "cuda":
        graph = InferenceGraph(model, 12)
        replay = graph(**obs)
        assert (graph.inputs["active_seats"] > 0).all()
        assert graph.inputs["action_mask"].any(dim=1).all()
        for key in expected:
            torch.testing.assert_close(replay[key], expected[key], atol=1e-3, rtol=0)
