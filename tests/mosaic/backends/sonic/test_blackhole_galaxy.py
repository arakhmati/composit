"""Compare host relaying across stock simulators with device Ethernet forwarding."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os

import numpy as np
import pytest

import composit as cnp
import mosaic
from mosaic.backends.sonic.blackhole_profile import SonicDevice

# Each 8-chip row folds at its midpoint in the stock 8x4 torus.
_ROWS = [
    [*range(left, left + 4), *range(right, right - 4, -1)] for left, right in [(0, 27), (4, 31), (12, 23), (8, 19)]
]
_LINKS = [(4, 2)] * 3 + [(4, 4)] + [(2, 4)] * 3


def _pipeline(library, programs, plan, rows, inputs, weights, profile_path, pipe=None):
    def address(name):
        return (plan[name + "_BANK"] << 32) + plan["DRAM_BASE"]

    with SonicDevice(library, len(rows) * len(rows[0]), profile_path=profile_path) as device:
        first = inputs is not None
        if pipe is not None:
            if not first:
                pipe.send_bytes(b"ready")
            if not pipe.poll(60):
                raise TimeoutError("Waiting for the other Galaxy worker")
            message = pipe.recv_bytes()
            if first:
                assert message == b"ready"
            else:
                inputs = np.frombuffer(message, dtype="<f4").reshape(len(rows), 8, 16)
        for row, x in zip(rows, inputs):
            device.write(row[0], address("A"), x)
            if not first:
                device.record_host_relay(row[-1], row[0], x.nbytes, destination_instance=1)
            for chip, image in zip(row, programs):
                device.write(chip, address("B"), weights[chip])
                device.start(chip, image, plan["DONE"])
        # All chips start together. Only the first chip of each row received A
        # from the host. Every following chip polls its Ethernet tile directly.
        device.wait(range(device.chips), 65536, phase="ethernet_pipeline")
        results = [
            np.frombuffer(device.read(chip, address("C"), plan["C_STEP"]), dtype="<f4").reshape(8, 16)
            for chip in range(device.chips)
        ]

        if pipe is not None:
            if first:
                pipe.send_bytes(b"".join(results[row[-1]].tobytes() for row in rows))
            pipe.close()
        return results


def _check_pipeline(tmp_path, library, rows, links, *, relay=False):
    rng = np.random.default_rng(42)
    inputs = rng.integers(-2, 3, (len(rows), 8, 16)).astype("f4")
    # Exact signed permutations and butterflies keep values representable in TF32.
    weights = []
    chips = len(rows) * len(rows[0])
    for _ in range(chips * (2 if relay else 1)):
        w = np.eye(16, dtype="f4")
        w[0, 1] = w[1, 0] = 1
        w[1, 1] = -1
        weights.append(rng.permutation(w) * rng.choice([-1, 1], size=16).astype("f4"))
    run = mosaic.compile(
        cnp.asarray(inputs[0]) @ cnp.asarray(weights[0]), output_path=tmp_path, backend="sonic", target="blackhole"
    )
    receive = [None] + [dst for _, dst in links]
    send = [src for src, _ in links] + [None]
    stages = list(zip(receive, send))
    images = {(rx, tx): run.link_firmware(receive=rx, send=tx, profile=True) for rx, tx in set(stages)}
    programs = [images[stage] for stage in stages]
    ctx = multiprocessing.get_context("spawn")
    args = library, programs, dict(run.plan), rows
    path = tmp_path / "pipeline.json"
    if relay:
        second = tmp_path / "second.json"
        left, right = ctx.Pipe()
        with left, right, ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
            one = pool.submit(_pipeline, *args, inputs, weights[:chips], path, left)
            two = pool.submit(_pipeline, *args, None, weights[chips:], second, right)
            outputs = one.result() + two.result()
        _check_report(second, rows, links, received=True)
    else:
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            outputs = pool.submit(_pipeline, *args, inputs, weights, path).result()
    _check_report(path, rows, links)
    for row, x in zip(rows, inputs):
        for base in range(0, len(outputs), chips):
            for local in row:
                chip = local + base
                x = x @ weights[chip]
                np.testing.assert_array_equal(outputs[chip], x, err_msg=f"chip {chip}")


def _check_report(path, rows, links, *, received=False):
    report = json.loads(path.read_text())
    totals = report["totals"]
    chips = report["phases"][0]["chips"]
    hops = len(chips) - len(rows)
    actual = report["phases"][0]["links"]
    assert {(e["source_chip"], e["source_port"], e["destination_chip"], e["destination_port"]) for e in actual} == {
        (src, tx, dst, rx) for row in rows for src, dst, (tx, rx) in zip(row, row[1:], links)
    }
    assert all(e["payload_bytes"] == 512 and e["bytes"] == 528 for e in actual)
    assert totals["mma"] == len(chips)
    assert totals["host_relay_bytes"] == (len(rows) * 512 if received else 0)
    assert totals["ethernet_payload_bytes"] == hops * 512
    assert totals["dram_read_bytes"] == len(rows) * 512 + len(chips) * 1024
    assert totals["dram_write_bytes"] == len(chips) * 512
    assert totals["ethernet_tx_commands"] == hops
    assert totals["ethernet_tx_bytes"] == totals["ethernet_rx_bytes"] == hops * 528
    assert all(chip["mvmul"] == 4 for chip in chips)
    if len(chips) == 64:
        assert totals["ethernet_off_board_tx_bytes"] == 4 * 528
        assert {i for i, c in enumerate(chips) if c["ethernet_off_board_tx_bytes"]} == {row[7] for row in rows}


@pytest.mark.skipif(not os.environ.get("COMPOSIT_BLACKHOLE_X4_SIMULATOR"), reason="requires libttsim_bh_x4.so")
def test_quietbox_ethernet(tmp_path):
    _check_pipeline(tmp_path, os.environ["COMPOSIT_BLACKHOLE_X4_SIMULATOR"], [[0, 1, 2, 3]], [(8, 3), (4, 4), (8, 3)])


@pytest.mark.skipif(not os.environ.get("COMPOSIT_BLACKHOLE_X64_SIMULATOR"), reason="requires local bh_x64 build")
@pytest.mark.parametrize("lane,reverse", [(0, False), (1, False), (0, True), (1, True)])
def test_dual_galaxy_ethernet(tmp_path, lane, reverse):
    # TT-Metal 16x4 dual Blackhole Galaxy mesh. Channels 2 and 3 connect
    # the chassis. Each half folds back on itself after four chips.
    rows = [half + [chip + 32 for chip in half] for half in _ROWS]
    links = [(a + lane, b + lane) for a, b in _LINKS + [(2, 2)] + _LINKS]
    if reverse:
        rows = [row[::-1] for row in rows]
        links = [(b, a) for a, b in reversed(links)]
    _check_pipeline(tmp_path, os.environ["COMPOSIT_BLACKHOLE_X64_SIMULATOR"], rows, links)


@pytest.mark.skipif(not os.environ.get("COMPOSIT_BLACKHOLE_X32_SIMULATOR"), reason="requires libttsim_bh_x32.so")
def test_two_galaxies_host_relay(tmp_path):
    _check_pipeline(tmp_path, os.environ["COMPOSIT_BLACKHOLE_X32_SIMULATOR"], _ROWS, _LINKS, relay=True)
