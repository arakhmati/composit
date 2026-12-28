"""Offline model-zoo coverage for the Blackhole graph compiler.

Compile the standard shapes for Galaxy. Use smaller shapes and independent
PyTorch references to exercise whole-model execution on stock single-chip TTSim.
"""

from functools import partial
from importlib.util import find_spec
import os
import shutil

import numpy as np
import pytest
import torch
from torch import nn

import composit as cnp
from composit.numpy.core import Input
import mosaic

pytestmark = pytest.mark.skipif(
    any(find_spec(name) is None for name in ("transformers", "torchvision", "diffusers"))
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires the model-zoo dependencies and RISC-V C++26 cross-compiler",
)


def _resnet(small):
    from torchvision.models import resnet50
    from torchvision.models.resnet import Bottleneck, conv1x1

    from model_zoo import resnet
    from ..x86.benchmark_model_zoo import as_parameters

    if small:
        # Keep all 16 torchvision bottlenecks and all four downsample paths.
        reference = nn.Sequential()
        reference.add_module("conv1", nn.Conv2d(3, 4, 7, stride=2, padding=3, bias=False))
        reference.add_module("bn1", nn.BatchNorm2d(4))
        reference.add_module("relu", nn.ReLU())
        reference.add_module("maxpool", nn.MaxPool2d(3, stride=2, padding=1))
        channels = 4
        for stage, count in enumerate((3, 4, 6, 3), start=1):
            stride = 1 if stage == 1 else 2
            downsample = nn.Sequential(conv1x1(channels, 16, stride), nn.BatchNorm2d(16))
            blocks = [Bottleneck(channels, 4, stride, downsample)]
            channels = 16
            blocks.extend(Bottleneck(channels, 4) for _ in range(count - 1))
            reference.add_module(f"layer{stage}", nn.Sequential(*blocks))
        reference.add_module("avgpool", nn.AdaptiveAvgPool2d(1))
        reference.add_module("flatten", nn.Flatten())
        reference.add_module("fc", nn.Linear(channels, 7))
    else:
        reference = resnet50(weights=None)

    size = 16 if small else 224
    image = torch.randn(1, 3, size, size)
    parameters = as_parameters(resnet.convert_parameters_to_numpy(reference, channels_last=True))
    model = resnet.resnet(cnp.asarray(image.numpy(), name="image"), parameters, channels_last=True)
    return model, parameters, partial(reference.eval(), image)


def _small_vae():
    from diffusers import AutoencoderKL

    from model_zoo.stable_diffusion import autoencoder_kl
    from ..x86.benchmark_model_zoo import as_parameters

    # All four up blocks, a channel-changing shortcut and 32 normalization groups.
    reference = AutoencoderKL(
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(32, 32, 32, 64),
        layers_per_block=2,
    ).decoder.eval()
    latents = torch.randn(1, 4, 1, 2)
    parameters = as_parameters(autoencoder_kl.convert_parameters_to_numpy(reference, channels_last=True))
    model = autoencoder_kl.decoder(cnp.asarray(latents.numpy(), name="latents"), parameters, channels_last=True)
    return model, parameters, partial(reference, latents)


def _case(name, small):
    from ..x86.benchmark_model_zoo import build_case

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        if name == "resnet50":
            return _resnet(small)
        if name == "vae" and small:
            return _small_vae()
        return build_case(name, small=small)


@pytest.mark.parametrize(
    "name,shape,attention_layers",
    [
        ("bert", (1, 128, 768), 12),
        ("qa", (1, 128, 2), 12),
        ("resnet50", (1, 1000), 0),
        ("vae", (1, 3, 512, 512), 1),
    ],
)
def test_galaxy_model_zoo_compile(tmp_path, name, shape, attention_layers):
    with torch.inference_mode():
        model, _, _ = _case(name, small=False)
    assert model.shape == shape
    run = mosaic.compile(model, backend="sonic", target="galaxy", output_path=tmp_path)
    assert run.plan["chips"] == 32
    assert run.plan["methods"].count("flash_attention") == attention_layers
    sharded = {method for method, chips in zip(run.plan["methods"], run.plan["op_chips"], strict=True) if chips == 32}
    assert sharded == {
        "resnet50": {"convolution", "pointwise"},
        "vae": {"convolution", "projection", "pointwise", "group_norm", "kernel"},
    }.get(name, set())
    if name == "vae":
        assert run.plan["methods"].count("group_norm") == 30
    assert 0 < run.plan["l1_bytes"] <= 1536 * 1024
    assert run.firmware


@pytest.mark.skipif(not os.environ.get("TT_METAL_SIMULATOR"), reason="requires stock Blackhole TTSim")
@pytest.mark.parametrize("name", ["bert", "qa", "resnet50", "vae"])
@pytest.mark.parametrize("autotune", [False, True])
def test_blackhole_model_zoo_inference(tmp_path, monkeypatch, name, autotune):
    from ..x86.benchmark_model_zoo import as_numpy

    with torch.inference_mode():
        model, parameters, reference = _case(name, small=True)
        expected = as_numpy(reference())

    def unexpected_python_operation(operation, *args):
        pytest.fail(f"Unexpected Python execution of {type(operation).__name__}")

    for operation in {type(data["operation"]) for _, data in model.graph.nodes(data=True)} - {Input}:
        monkeypatch.setattr(operation, "__call__", unexpected_python_operation)

    run = mosaic.compile(
        model,
        constants=parameters.values(),
        backend="sonic",
        target="blackhole",
        output_path=tmp_path,
        autotune=autotune,
    )
    perf = run.plan["performance"]
    assert perf["autotune"] is autotune
    assert perf["estimated_cycles"] <= perf["baseline_cycles"]
    assert run.plan["chips"] == 1
    assert run.plan["methods"].count("flash_attention") == {"bert": 2, "qa": 2, "resnet50": 0, "vae": 1}[name]
    actual = run()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    # TTSim truncates FP32 inputs to TF32 at every convolution and projection.
    relative_error = np.linalg.norm(actual - expected) / np.linalg.norm(expected)
    assert relative_error < (0.02 if name == "vae" else 0.003), relative_error
