"""Check that the reimplemented SSDA4Drug and SCAD modules match the legacy ones.

The legacy files are snapshots taken outside the repository (see LEGACY_DIR); the test
is skipped when they are absent.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from frameworks.SCAD import modules as scad_new  # noqa: E402
from frameworks.SSDA4Drug import modules as ssda_new  # noqa: E402

LEGACY_DIR = Path("/tmp/legacy")
BATCH = 6


def _load_legacy(filename):
    path = LEGACY_DIR / filename
    if not path.exists():
        pytest.skip(f"legacy snapshot {path} not found")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def legacy_ssda():
    return _load_legacy("legacy_ssda_modules.py")


@pytest.fixture(scope="module")
def legacy_scad():
    return _load_legacy("legacy_scad_modules.py")


# name -> (legacy fixture, builder(module), input width, kwargs for forward)
CASES = {
    "MLP": ("ssda", lambda m: m.MLP(input_dim=50, latent_dim=16, h_dims=[32, 24]), 50, {}),
    "DAE": ("ssda", lambda m: _dae(m, [32, 24]), 50, {}),
    "DAE_one_hidden": ("ssda", lambda m: _dae(m, [32]), 50, {}),
    "Predictor": ("ssda", lambda m: m.Predictor(16, 8), 16, {}),
    "Predictor_adentropy": ("ssda", lambda m: m.Predictor_adentropy(num_class=2, inc=8, temp=0.05), 8, {}),
    "Predictor_adentropy_reverse": (
        "ssda",
        lambda m: m.Predictor_adentropy(num_class=2, inc=8, temp=0.05),
        8,
        {"reverse": True, "eta": 0.3},
    ),
    "FX": ("scad", lambda m: m.FX(0.3, 50, 32), 50, {}),
    "MTLP": ("scad", lambda m: m.MTLP(0.3, 32, 16), 32, {}),
    "Discriminator": ("scad", lambda m: m.Discriminator(0.3, 32), 32, {}),
}
GRAD_CASES = ["Predictor_adentropy_reverse", "Discriminator"]


def _dae(module, hidden):
    kwargs = dict(input_dim=16, AE_input_dim=50, AE_h_dims=hidden, drop=0.1)
    if module.__name__.startswith("legacy"):
        # call-site arguments the legacy constructor received in the benchmark
        kwargs.update(fc_dim=256, pretrained_weights=None)
    return module.DAE(**kwargs)


def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def _build_pair(name, request):
    family, build, width, fwd_kwargs = CASES[name]
    legacy_module = request.getfixturevalue(f"legacy_{family}")
    new_module = {"ssda": ssda_new, "scad": scad_new}[family]
    _seed()
    old = build(legacy_module)
    _seed()
    new = build(new_module)
    return old, new, width, fwd_kwargs


def _copy_by_order(src, dst):
    with torch.no_grad():
        for a, b in zip(src.parameters(), dst.parameters(), strict=True):
            b.copy_(a)
        for a, b in zip(src.buffers(), dst.buffers(), strict=True):
            b.copy_(a)


def _outputs(model, x, kwargs):
    _seed()
    out = model(x, **kwargs)
    return out if isinstance(out, tuple) else (out,)


def _input(width, requires_grad=False):
    g = torch.Generator().manual_seed(123)
    return torch.randn(BATCH, width, generator=g).requires_grad_(requires_grad)


@pytest.mark.parametrize("name", list(CASES))
def test_init_identical(name, request):
    old, new, _, _ = _build_pair(name, request)
    old_params, new_params = list(old.parameters()), list(new.parameters())
    assert len(old_params) == len(new_params)
    for a, b in zip(old_params, new_params):
        assert a.shape == b.shape
        assert torch.equal(a, b)


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("name", list(CASES))
def test_forward_identical(name, mode, request):
    old, new, width, kwargs = _build_pair(name, request)
    _copy_by_order(old, new)
    getattr(old, mode)()
    getattr(new, mode)()
    x = _input(width)
    old_out, new_out = _outputs(old, x, kwargs), _outputs(new, x, kwargs)
    assert len(old_out) == len(new_out)
    for a, b in zip(old_out, new_out):
        assert a.shape == b.shape
        assert torch.allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("name", GRAD_CASES)
def test_input_gradients_identical(name, request):
    old, new, width, kwargs = _build_pair(name, request)
    _copy_by_order(old, new)
    grads = []
    for model in (old, new):
        x = _input(width, requires_grad=True)
        _outputs(model, x, kwargs)[0].sum().backward()
        grads.append(x.grad)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


# ---------------------------------------------------------------------------
# Lightning modules: same weights and seeds -> identical losses, logs and gradients
# ---------------------------------------------------------------------------


def _load_legacy_lightning(filename, package):
    path = LEGACY_DIR / filename
    if not path.exists():
        pytest.skip(f"legacy snapshot {path} not found")
    # Load inside the framework package so the legacy relative imports resolve.
    spec = importlib.util.spec_from_file_location(f"{package}._legacy_lightning", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record_logs(model):
    logs = {}

    def log(name, value, **kwargs):
        logs[name] = (float(value), kwargs.get("prog_bar", False), kwargs.get("on_step"), kwargs.get("on_epoch"))

    model.log = log
    return logs


def _run(model, fn):
    """Reseed, run fn(model), backprop if it returns a scalar loss; return (output, logs, grads)."""
    logs = _record_logs(model)
    model.zero_grad(set_to_none=True)
    _seed()
    out = fn(model)
    grads = None
    if isinstance(out, torch.Tensor) and out.requires_grad and out.dim() == 0:
        out.backward()
        grads = [None if p.grad is None else p.grad.clone() for p in model.parameters()]
    return out, logs, grads


def _assert_same_run(a, b):
    out_a, logs_a, grads_a = a
    out_b, logs_b, grads_b = b
    if isinstance(out_a, torch.Tensor):
        assert torch.equal(out_a, out_b)
    elif isinstance(out_a, dict):
        assert out_a.keys() == out_b.keys()
        for k in out_a:
            assert torch.equal(out_a[k], out_b[k])
    else:
        assert out_a == out_b
    assert logs_a == logs_b
    assert (grads_a is None) == (grads_b is None)
    if grads_a is not None:
        assert len(grads_a) == len(grads_b)
        for ga, gb in zip(grads_a, grads_b):
            assert (ga is None and gb is None) or torch.equal(ga, gb)


def _assert_same_optimizer(old, new):
    groups_old, groups_new = old.configure_optimizers().param_groups, new.configure_optimizers().param_groups
    assert len(groups_old) == len(groups_new)
    for ga, gb in zip(groups_old, groups_new):
        assert {k: v for k, v in ga.items() if k != "params"} == {k: v for k, v in gb.items() if k != "params"}
        assert [p.shape for p in ga["params"]] == [p.shape for p in gb["params"]]


def _ssda_pair(encoder):
    legacy = _load_legacy_lightning("legacy_ssda_lightning.py", "frameworks.SSDA4Drug")
    from frameworks.SSDA4Drug.lightning_module import SSDA4DrugLightningModule

    def build(cls):
        _seed()
        if encoder == "DAE":
            extractor = ssda_new.DAE(input_dim=16, AE_input_dim=50, AE_h_dims=[32, 24], drop=0.1)
        else:
            extractor = ssda_new.MLP(input_dim=50, latent_dim=16, h_dims=[32, 24], drop_out=0.3)
        return cls(
            feature_extractor=extractor,
            predictor=ssda_new.Predictor(16, 8, drop_out=0.3),
            predictor_adentropy=ssda_new.Predictor_adentropy(num_class=2, inc=8, temp=0.05),
            uses_dae=encoder == "DAE",
            lr_f=1e-3,
            lr_c=2e-3,
            weight_decay=1e-4,
            lambda_sup_t=0.7,
            lambda_ent=0.3,
            lambda_fgm=0.4,
            grl_eta=0.2,
            fgm_eps=0.05,
            class_weights=torch.tensor([0.8, 1.3]),
            lambda_rec_source=0.6,
            lambda_rec_target=0.9,
        )

    return build(legacy.SSDA4DrugLightningModule), build(SSDA4DrugLightningModule)


def _ssda_batch(with_labeled_target):
    g = torch.Generator().manual_seed(7)
    batch = {
        "source": (torch.randn(BATCH, 50, generator=g), torch.rand(BATCH, generator=g)),
        "unlabeled_target": (torch.randn(BATCH, 50, generator=g), torch.zeros(BATCH)),
    }
    if with_labeled_target:
        batch["labeled_target"] = (torch.randn(4, 50, generator=g), torch.tensor([0.0, 1.0, 1.0, 0.0]))
    return batch


@pytest.mark.parametrize("with_labeled_target", [True, False])
@pytest.mark.parametrize("encoder", ["DAE", "MLP"])
def test_ssda_lightning_identical(encoder, with_labeled_target):
    old, new = _ssda_pair(encoder)
    batch = _ssda_batch(with_labeled_target)
    eval_batch = batch["source"]
    steps = [
        lambda m: m.training_step(batch, 0),
        lambda m: m(eval_batch[0]),
        lambda m: m.validation_step(eval_batch, 0),
        lambda m: m.test_step(eval_batch, 0),
    ]
    for step in steps:
        _assert_same_run(_run(old, step), _run(new, step))
    _assert_same_optimizer(old, new)


def test_scad_lightning_identical():
    legacy = _load_legacy_lightning("legacy_scad_lightning.py", "frameworks.SCAD")
    from frameworks.SCAD.lightning_module import SCADLightningModule

    def build(cls):
        _seed()
        return cls(input_dim=50, h_dim=32, predictor_z_dim=16, dropout=0.3, lr=0.01, lam1=0.7)

    old, new = build(legacy.SCADLightningModule), build(SCADLightningModule)
    g = torch.Generator().manual_seed(11)
    labels = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    source = (torch.randn(BATCH, 50, generator=g), labels)
    target = (torch.randn(BATCH + 2, 50, generator=g), torch.zeros(BATCH + 2))

    @torch.no_grad()  # Lightning runs test steps without autograd
    def test_epoch(m):
        m.on_test_start()
        for idx in range(3):
            m.test_step((torch.randn(BATCH, 50, generator=torch.Generator().manual_seed(idx)), labels), 0, idx)
        m.on_test_epoch_end()
        return None

    steps = [
        lambda m: m.training_step((source, target), 0),
        lambda m: m(source[0]),
        lambda m: m.validation_step(source, 0),
        test_epoch,
    ]
    for step in steps:
        _assert_same_run(_run(old, step), _run(new, step))
    _assert_same_optimizer(old, new)
