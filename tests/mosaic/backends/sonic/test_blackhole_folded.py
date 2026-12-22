"""Frozen ResNet-50. Exercise the same layouts on the host and in stock TTSim."""

import json
import os
import shutil
from collections import Counter

import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic.blackhole_bfp import fold_bn, round_bfp8_b


def test_fold_bn():
    rng = np.random.default_rng(149)
    w = rng.standard_normal((96, 3, 3, 32), dtype=np.float32)
    mean, gamma, beta = rng.standard_normal((3, 96), dtype=np.float32)
    var = rng.random(96, dtype=np.float32)
    gain = gamma / np.sqrt(var + np.float32(1e-5))
    scaled, bias = fold_bn(w, mean, var, gamma, beta, 1e-5, 64)
    np.testing.assert_allclose(scaled, w * gain[:, None, None, None], rtol=3e-7)
    assert bias.size == 96 + 2 * 16
    for start, n, offset in ((0, 64, 0), (64, 32, 80)):
        block = bias[offset : offset + n + 16]
        exp = block[: n // 16].astype(int) - 133
        assert not block[n // 16 : 16].any()
        codes = block[16:].reshape(-1, 16)
        result = np.ldexp(np.where(codes & 128, -1, 1) * (codes & 127), exp[:, None])
        expected = (beta - mean * gain)[start : start + n].reshape(-1, 16)
        np.testing.assert_array_equal(result, round_bfp8_b(expected))
    for malformed in (w[0], w[:, :, :, :0], np.zeros(())):
        with pytest.raises(ValueError, match="OHWI"):
            fold_bn(malformed, mean, var, gamma, beta, 1e-5, 64)
    for size in [0, -16, 3, 144, True]:
        with pytest.raises(ValueError):
            fold_bn(w, mean, var, gamma, beta, 1e-5, size)


def test_folded_guard(tmp_path):
    w = cnp.asarray(np.ones((16, 1, 1, 16), dtype=np.float32))
    x = cnp.asarray(np.zeros((16, 8, 8, 16), dtype=np.float32))
    y = cnp.nn.convolution(x, w, channels_last=True)
    options = dict(backend="sonic", target="blackhole", autotune=True, precision="bfp8_b_folded", output_path=tmp_path)
    with pytest.raises(ValueError, match="fidelity_phases"):
        mosaic.compile(y, constants=[w], **options)
    with pytest.raises(ValueError, match="frozen"):
        mosaic.compile(y, fidelity_phases=2, **options)
    with pytest.raises(NotImplementedError, match="ResNet-50"):
        mosaic.compile(y, constants=[w], fidelity_phases=2, **options)


@pytest.mark.skipif(
    not os.getenv("TT_METAL_SIMULATOR")
    or not (shutil.which("riscv64-linux-gnu-g++-14") or shutil.which("riscv64-linux-gnu-g++")),
    reason="requires Blackhole TTSim and a RISC-V C++26 compiler",
)
def test_folded_resnet50(tmp_path):
    torch = pytest.importorskip("torch")
    models = pytest.importorskip("torchvision.models")
    from model_zoo import resnet

    # A single positive path doubles at each of 16 residuals. Distinct
    # images in both batch tiles catch seams and output offsets. Two
    # opposite-signed classifier columns exercise the final partial panel.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        model = models.resnet50(weights=None).eval()
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                # Make gain exactly 1, avoiding a shared-exponent
                # saturation at 127/128 on every nominal identity.
                module.running_var.fill_(1 - module.eps)
            if isinstance(module, torch.nn.Conv2d):
                module.weight.zero_()
                mid = module.kernel_size[0] // 2
                module.weight[0, 0, mid, mid] = 1
        model.fc.weight.zero_()
        model.fc.bias.zero_()
        model.fc.weight[0, 0] = 2**-16
        model.fc.weight[-1, 0] = -(2**-16)
    params = {
        name: cnp.asarray(data, name=name)
        for name, data in resnet.convert_parameters_to_numpy(model, channels_last=True).items()
    }
    image = np.zeros((16, 3, 224, 224), dtype=np.float32)
    image[:, 0] = np.arange(1, 17, dtype=np.float32)[:, None, None]
    scores = resnet.resnet(cnp.asarray(image, name="image"), params, channels_last=True)
    run = mosaic.compile(
        scores,
        backend="sonic",
        target="blackhole",
        autotune=True,
        fidelity_phases=2,
        precision="bfp8_b_folded",
        constants=params.values(),
        output_path=tmp_path,
    )
    assert run.plan["output_format"] == "bf16"
    assert Counter(x["format"] for x in run.plan["precision_inputs"]) == {"bf16": 3, "bfp8_b": 106}
    perf = run.plan["performance"]
    assert perf["batch_tiles"] == perf["batch_tiles_per_pass"] == 2
    assert perf["batch_tile_size"] == 8
    assert perf["mvmul"] == 2 * perf["mma"] - 6400
    assert perf["dram_write_bytes"] == 32000
    ops = perf["operations"]
    assert sum(op["mvmul"] for op in ops) == perf["mvmul"]
    assert perf["warm_calibration"] == "folded_b16_sim_v4"
    assert 0 < perf["warm_estimated_cycles"] == sum(op["warm_estimated_cycles"] for op in ops)
    pipeline = perf["warm_pipeline_estimated_cycles"]
    assert 0 < pipeline == sum(op["warm_pipeline_estimated_cycles"] for op in ops)
    assert pipeline < perf["warm_estimated_cycles"]
    convs = [o for o in ops if o.get("conv_norm")]
    assert len(convs) == 53
    assert all(o["weight_format"] == o["bias_format"] == o["output_format"] == "bfp8_b" for o in convs)
    assert all(o["accumulator_format"] == "bf16" and o["fidelity_phases"] == 2 for o in convs)
    assert Counter(o["partial_format"] for o in convs) == {"bf16": 23, "bfp8_b": 30}
    assert Counter(o["input_format"] for o in convs) == {"bf16": 3, "bfp8_b": 50}
    assert Counter(o["reduction_step"] for o in convs[1:]) == {16: 46, 32: 6}
    assert Counter(o["spatial_waves"] for o in convs[1:]) == {1: 44, 2: 8}
    # In the 14x14 stage each contraction reads one 128-column filter
    # per team. Each expansion shares inputs between two such blocks.
    projections = Counter(
        (tuple(o["block"]), o["channel_teams"], o["resident_norm_bytes"], o["max_mma_per_core"])
        for o in convs[1:]
        if o["spatial_waves"] == 1
    )
    assert projections[((64, 128, 1024), 2, 144, 4096)] == 5
    assert projections[((64, 128, 256), 4, 288, 4096)] == 6
    # Half-stripe cuts keep the 28x28 projection to 28 strips per worker.
    assert projections[((64, 128, 512), 2, 144, 7168)] == 1
    assert {o["activation_readers"] for o in convs[1:]} == {1, 2}
    # The first filter uses a synchronous grid barrier after pooling.
    # Subsequent convolutions reuse the preceding producer's barrier.
    prefetches = {op["prefetch_filter_for"] for op in ops if "prefetch_filter_for" in op}
    assert prefetches == {op["index"] for op in convs[2:]}
    for producer, consumer in zip(ops, ops[1:]):
        if "prefetch_filter_for" in producer:
            assert producer["prefetch_filter_for"] == consumer["index"]
    assert Counter(tuple(op["noc_transaction_ids"]["filter"]) for op in convs[1:]) == {
        (): 11,
        (6,): 25,
        (6, 12): 16,
    }
    for op in convs[1:]:
        ids = op["noc_transaction_ids"]
        if 12 in ids["filter"]:
            assert op["filter_replica_group"] == 10 and op["index"] in prefetches
        if op["reduction_step"] == 32:
            assert ids["halo"] == [11]
        assert len(ids["activation"]) == 2 * op["activation_readers"]
        used = [tag for tags in ids.values() for tag in tags]
        assert len(used) == len(set(used))
        assert all(0 < tag < 16 for tag in used)
    assert convs[0]["block"] == [8, 64, 256]
    assert convs[0]["pool_halo_bytes"] == 14464
    assert convs[0]["resident_filter_bytes"] == 17408
    assert convs[0]["resident_norm_bytes"] == 80
    assert ops[-3]["fidelity_phases"] == 1
    assert ops[-2]["weight_format"] == ops[-2]["bias_format"] == ops[-1]["output_format"] == "bf16"
    with torch.no_grad():
        model.conv1.weight.zero_()
    # A mutation after compilation cannot change a frozen folded filter.
    output = np.empty((16, 1000), dtype=np.float32)
    profile = tmp_path / "trace.json"
    assert run(out=output, profile_path=profile) is output
    expected = image[:, 0, 0, 0]
    np.testing.assert_allclose(output[:, 0], expected, rtol=0.025)
    np.testing.assert_allclose(output[:, -1], -expected, rtol=0.025)
    assert not output[:, 1:-1].any()
    counters = json.loads(profile.read_text())["totals"]
    for field in ("mma", "mvmul", "dram_read_bytes_per_bank", "dram_write_bytes_per_bank"):
        assert counters[field] == (list(perf[field]) if field.endswith("per_bank") else perf[field])
