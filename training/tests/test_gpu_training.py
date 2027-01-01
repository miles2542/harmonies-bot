from types import SimpleNamespace

import harmonies_py as hp
import numpy as np
import pytest
import torch.nn.functional as F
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

gpu_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP")


def _cos(x, y):
    return F.cosine_similarity(x.float().flatten(), y.float().flatten(), dim=0).item()


@gpu_only
@pytest.mark.parametrize("d", [96, 128, 192])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_operators(d, dtype):
    from training.fast_kernels import add_bcast_silu, hex_pre_pw1

    torch.manual_seed(18)
    side = torch.arange(4, device="cuda", dtype=torch.uint8).repeat(4)
    b = len(side)
    def data(*shape):
        return torch.randn(*shape, device="cuda", dtype=dtype).requires_grad_()

    x = data(b, 26, d)
    w = torch.ones(d, device="cuda", dtype=dtype, requires_grad=True)
    bias = torch.zeros_like(w, requires_grad=True)
    dw = (data(7, d) / 7**0.5).detach().requires_grad_()
    inputs = x, w, bias, dw
    cat, pool, *_ = hex_pre_pw1(*inputs, side)
    ref = [t.detach().float().requires_grad_() for t in inputs]
    xx, ww, bb, dd = ref
    counts = torch.tensor(hp.hex_counts(), device="cuda")[side.long()]
    active = (torch.arange(26, device="cuda")[None, :] < counts[:, None]).unsqueeze(-1)
    y = F.layer_norm(xx, (d,), ww, bb) * active
    n = torch.as_tensor(hp.neighbors_table(), device="cuda").long()[side.long()]
    rows = torch.arange(b, device="cuda")[:, None, None]
    nb = F.pad(y, (0, 0, 0, 1))[rows, n]
    target = torch.cat([y, nb.sum(2), y * dd[0] + (nb * dd[1:]).sum(2)], -1)
    gp = torch.cat([y.sum(1) / counts[:, None], y.masked_fill(~active, -torch.inf).max(1).values], -1)
    tol = .004 if dtype == torch.float16 else .02
    assert not cat.masked_select(~active).any()
    for a, z in [(cat, target), (pool, gp)]:
        torch.testing.assert_close(a.float(), z, atol=tol, rtol=0)
    dc, dg = torch.randn_like(cat), torch.randn_like(pool)
    grads = torch.autograd.grad((cat, pool), inputs, (dc, dg))
    refs = torch.autograd.grad((target, gp), ref, (dc.float(), dg.float()))
    assert not grads[0].masked_select(~active).any()
    for actual, expected in zip(grads, refs):
        assert torch.isfinite(actual).all()
        assert _cos(actual, expected) >= .999
        if dtype == torch.float16:
            assert (actual.float() - expected).norm() / expected.norm() < .01

    a, v = data(b, 26, d), data(b, d).detach().float().requires_grad_()
    aa, vv = [t.detach().float().requires_grad_() for t in (a, v)]
    out = add_bcast_silu(a, v)
    reference = F.silu(aa + vv[:, None])
    grad = torch.randn_like(out)
    actual = torch.autograd.grad(out, (a, v), grad)
    expected = torch.autograd.grad(reference, (aa, vv), grad.float())
    for r, t in zip((out, *actual), (reference, *expected)):
        assert _cos(r, t) >= .9999
        if dtype == torch.float16:
            torch.testing.assert_close(r.float(), t, atol=.002, rtol=0)


@gpu_only
@pytest.mark.parametrize("preset", ["base", "medium", "large", "xlarge"])
def test_native_training(preset):
    from training.fast_kernels import O2MasterOptimizer
    from training.export_weights import export_hrm1_bytes

    torch.manual_seed(1234)
    batch = _sample_diverse_batch(32, 77)
    obs = {k: torch.from_numpy(v) for k, v in batch.items()}
    gpu = {k: v.cuda() for k, v in obs.items()}
    ref = HarmoniesNet(preset)
    master = HarmoniesNet(preset).cuda()
    master.load_state_dict(ref.state_dict())
    opt = torch.optim.AdamW(master.parameters(), fused=True, lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, growth_interval=2)
    native = O2MasterOptimizer(master, opt, scaler, torch.float16)

    def loss(out):
        return sum(t.float().square().mean() for t in out.values())

    truth = ref(**obs, mask_illegal=False, return_aux=True)
    loss(truth).backward()
    with torch.amp.autocast("cuda", dtype=torch.float16):
        baseline = master(**gpu, mask_illegal=False, return_aux=True)
    (loss(baseline) * 1024).backward()
    fast = native.model(**gpu, mask_illegal=False, return_aux=True)
    (loss(fast) * 1024).backward()
    for k in ("policy_logits", "v_dec_win"):
        mask = obs["action_mask"].bool() if k == "policy_logits" else slice(None)
        torch.testing.assert_close(fast[k].float().cpu()[mask], truth[k][mask], rtol=0, atol=.005)
    def cosines(model):
        return [_cos(p.grad, q.grad.cpu()) for p, q in zip(ref.parameters(), model.parameters())
                if p.grad.norm() > 1e-4]
    cos = cosines(native.model)
    base = cosines(master)
    print(preset, "cosine", len(cos), sum(cos)/len(cos), min(cos), min(base))
    assert len(cos) > 100 and sum(cos)/len(cos) >= .990
    assert min(cos) >= min(base) - .01
    with torch.no_grad():
        graph = InferenceGraph(native.model, 32)
        eager = native.model(**gpu)
        replay = graph(**gpu)
        for k in eager:
            torch.testing.assert_close(eager[k], replay[k], atol=.001, rtol=0)
    initial = [p.detach().clone() for p in master.parameters()]
    hook = native.model.hex_stem.weight.register_hook(lambda g: torch.full_like(g, torch.inf))
    native.step(loss(native.model(**gpu, mask_illegal=False, return_aux=True)), 1.)
    hook.remove()
    assert scaler.get_scale() == 512
    assert all(torch.equal(p, q) for p, q in zip(initial, master.parameters()))
    for _ in range(10):
        native.step(loss(native.model(**gpu, mask_illegal=False, return_aux=True)), 1.)
    assert scaler.get_scale() > 512
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in master.parameters())
    assert not torch.equal(initial[0], next(master.parameters()))
    blob, *_ = export_hrm1_bytes(master)
    rust = hp.rust_hrm1_forward_batch(blob, *batch.values(), mask_illegal=True)
    with torch.no_grad():
        expected = master.cpu()(**obs)
    for key, value in expected.items():
        torch.testing.assert_close(torch.from_numpy(rust[key]), value, atol=.002, rtol=0)

@torch.no_grad()
def test_hrm1_inference_loader():
    from training.export_weights import export_hrm1_bytes, load_hrm1_model, make_f16_dequantized_copy

    model = HarmoniesNet("medium")
    blob, *_ = export_hrm1_bytes(model)
    loaded = load_hrm1_model(blob)
    rounded, table = make_f16_dequantized_copy(model)
    obs = {k: torch.from_numpy(v) for k, v in _sample_diverse_batch(8).items()}
    actual = loaded(**obs)
    expected = rounded(**obs, fused_card_embed_override=table)
    for k in expected:
        torch.testing.assert_close(actual[k], expected[k], atol=0, rtol=0)
    with pytest.raises(ValueError):
        load_hrm1_model(blob[:-1])


@torch.no_grad()
def test_macro_batch_scheduler_preserves_games():
    from training.export_weights import export_hrm1_bytes
    from training.gpu_search import _BYTES, _IDS, _RESULT, _WIDTH, _views

    class ZeroEvaluator:
        capacity = 2

        def __init__(self):
            self.slots = [(np.zeros((2, _WIDTH), np.uint16), np.zeros((2, _IDS), np.uint8),
                           np.zeros((2, _RESULT), np.float32)) for _ in range(2)]
            self.evals = 0

        def acquire(self, index):
            return self.slots[index]

        def submit(self, index, count):
            self.evals += count
            features, ids, _ = self.slots[index]
            assert np.isfinite(features[:count].view(np.float16)).all()
            obs = _views(torch.from_numpy(ids[:count]), _BYTES)
            assert torch.all((obs["active_seats"] >= 1) & (obs["active_seats"] <= 4))
            assert torch.all(obs["side_idx"] < 4)
            assert torch.all(obs["card_ids"] < 73)
            assert torch.all(obs["opp_card_ids"] < 73)

    model = HarmoniesNet()
    for param in model.parameters():
        param.zero_()
    blob, *_ = export_hrm1_bytes(model)
    opts = dict(weights_bytes=blob, search_mode="macro", macro_eval_budget=8,
                macro_w_root=2, macro_k_root=3, num_games=5, num_threads=2, use_int8=False)
    baseline = hp.rust_generate_reanalyze_batch(**opts)
    runner = ZeroEvaluator()
    actual = hp.rust_generate_reanalyze_batch(**opts, gpu_eval=runner)
    assert actual["gpu_evals"] == runner.evals > 0
    assert actual["num_decisions"] > 0 and actual["num_afterstates"] > 0
    for k, v in baseline.items():
        np.testing.assert_array_equal(actual[k], v)


def test_resolve_gpu_devices(monkeypatch):
    from training.generate_reanalyze_shards import _resolve_gpu_devices

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _resolve_gpu_devices(0, 4) == ["0", "1"]
    assert _resolve_gpu_devices(1, 4) == []
    assert _resolve_gpu_devices(0, 1) == []
    assert _resolve_gpu_devices(4, 4) == ["0", "1"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")
    assert _resolve_gpu_devices(0, 4) == ["2", "3"]
    assert _resolve_gpu_devices(2, 4) == ["2", "3"]
