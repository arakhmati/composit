"""Host-side Blackhole weight encoding. No accelerator or simulator required."""

from hashlib import sha256

import numpy as np
import pytest

from mosaic.backends.sonic.blackhole_bfp import (
    pack_bf16,
    pack_bfp8_b,
    pack_stream_filter,
    round_bfp8_b,
    unpack_bf16,
    unpack_bfp8_b,
    unpack_stream_filter,
)


def test_ttnn_bfp8_b_reference():
    # TTNN 0.84.0, ttnn._ttnn.bfp_utils.pack_bfp8(x.ravel(), False, False)
    # then unpack_bfp8(packed, False, False). Its face-major 32×32 tiles
    # have four 16×16 faces per exponent prefix. Compare every bit without
    # requiring a TTNN installation or initializing a device in CI.
    rows = np.arange(16 * 32, dtype=np.uint32)[:, None] * np.uint32(2654435761)
    x = (rows + np.arange(16, dtype=np.uint32) * np.uint32(0x308000)).view(np.float32)
    packed = pack_bfp8_b(x, group_tiles=4)
    assert packed.dtype == np.uint8 and packed.shape == (32 * 272,)
    assert sha256(packed).hexdigest() == "48412a4b95b179f294426e550e4861e21615b1e3c5122726002af92538ad4a97"
    decoded = unpack_bfp8_b(packed, x.shape, group_tiles=4)
    assert sha256(decoded).hexdigest() == "7fcc7e34d5db3a9c82b7eeb2499d3dcb9ae16e3ac866b3a417a08e359cf40633"


def test_align_before_rounding_and_saturate():
    # Just above a tie before alignment, exactly at a tie afterwards.
    near = np.array(0x3F020001, dtype=np.uint32).view(np.float32)
    x = np.array([1, -1, near, 1 + 1 / 128, 1 + 3 / 128, 1.999, -1.999, 1 / 128, -3 / 128, -0.0, 1e-40], np.float32)
    packed = pack_bfp8_b(x[None])
    assert packed[0] == 127 and not packed[1:16].any()
    assert packed[16:27].tolist() == [64, 192, 32, 64, 66, 127, 255, 0, 130, 0, 0]
    assert not packed[27:].any()
    np.testing.assert_array_equal(round_bfp8_b(x) * 64, [64, -64, 32, 64, 66, 127, -127, 0, -2, 0, 0])


def test_ohwi_stem_padding_and_output_channel_groups():
    # K=147 occupies ten faces. Channel 16 has its own exponent even
    # though the last panel has just one live channel.
    w = np.ones((17, 7, 7, 3), dtype=np.float32)
    w[16] = -0.25
    packed = pack_bfp8_b(w).reshape(2, 10, 272)
    np.testing.assert_array_equal(packed[0, -1, :3], 127)
    np.testing.assert_array_equal(packed[1, -1, :3], 125)
    assert not packed[:, -1, 3:16].any()
    assert not packed[:, -1, 16 + 3 * 16 :].any()
    assert not packed[1, :, 16:].reshape(-1, 16)[:, 1:].any()
    np.testing.assert_array_equal(unpack_bfp8_b(packed, w.shape), w)
    np.testing.assert_array_equal(pack_bfp8_b(w.reshape(17, -1).T), packed.ravel())


@pytest.mark.parametrize("block,depth", [(80, 64), (96, 128), (128, 1024), (32, 64)])
def test_stream_filter_group_order_and_tails(block, depth):
    # 13 output panels × 9 K tiles. Build the wire bytes independently
    # from exact powers of two and seven-bit integer magnitudes.
    rng = np.random.default_rng(882)
    exp = rng.integers(110, 138, (13, 144), dtype=np.uint8)
    mag = rng.integers(64, 128, (13, 144, 16), dtype=np.uint8)
    code = mag | (rng.integers(0, 2, mag.shape, dtype=np.uint8) << 7)
    values = np.ldexp(mag.astype(np.float32), exp[..., None].astype(np.int32) - 133)
    w = np.where(code >= 128, -values, values).transpose(0, 2, 1).reshape(208, 3, 3, 16)
    expected = bytearray()
    for first in range(0, 13, block // 16):
        end = min(first + block // 16, 13)
        for start in range(0, 144, depth):
            for p in range(first, end, 4):
                group = slice(p, min(p + 4, end)), slice(start, start + depth)
                expected.extend(exp[group].tobytes())
                expected.extend(code[group].tobytes())
    packed = pack_stream_filter(w, block, depth)
    assert packed.tobytes() == expected
    np.testing.assert_array_equal(unpack_stream_filter(packed, w.shape, block, depth), w)


def test_full_srca_groups_share_one_exponent_prefix():
    w = np.random.default_rng(312).standard_normal((128, 1, 1, 128), dtype=np.float32)
    np.testing.assert_array_equal(pack_bfp8_b(w, group_tiles=32), pack_stream_filter(w, 128, 128))


def test_bf16_round_to_nearest_even():
    bits = np.array([0x3F808000, 0xBF818000, 0x3F808001, 0x7F800000, 0xFFC00001, 0x80000000, 0x00008001], np.uint32)
    words = pack_bf16(bits.view(np.float32))
    assert words.dtype == np.uint16
    assert words.tolist() == [0x3F80, 0xBF82, 0x3F81, 0x7F80, 0x7FC0, 0x8000, 0x0001]
    np.testing.assert_array_equal(unpack_bf16(words).view(np.uint32), words.astype(np.uint32) << 16)


def test_invalid_bfp_layouts():
    with pytest.raises(ValueError, match="divide"):
        pack_bfp8_b(np.ones((16, 32)), group_tiles=3)
    with pytest.raises(ValueError, match="multiples"):
        pack_stream_filter(np.ones((64, 7, 7, 3)), 64, 128)
    with pytest.raises(ValueError, match="272"):
        unpack_bfp8_b(bytes(271), (16, 16))
