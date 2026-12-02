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
