import numpy as np
import pytest
from scipy.special import erf

import composit as cnp
import mosaic


def test_binary_broadcasts(tmp_path):
    rng = np.random.default_rng(43)
    cases = [
        ((), ()),
        ((2, 3, 8), (2, 3, 8)),  # Residual
        ((2, 3, 5), (5,)),  # Final-axis bias
        ((1, 16), (16,)),  # ResNet classifier with batch one
        ((2, 3, 5), (2, 3, 1)),  # Layer normalization
        ((2, 3, 5, 5), (2, 1, 1, 5)),  # Attention mask
        ((1, 3, 1, 1), (2, 3, 4, 5)),  # Channels-first scale
        ((2, 3, 5, 4, 7), (2, 1, 1, 4, 1)),  # Group normalization
        ((2, 1, 5), (3, 1)),  # Both inputs broadcast
        ((), (2, 3, 5)),
        ((2, 3, 5), ()),
    ]
    outputs, expected = [], []
    for left, right in cases:
        a = rng.standard_normal(left, dtype=np.float32)
        b = rng.uniform(0.5, 1.5, right).astype(np.float32)
        x, y = cnp.asarray(a), cnp.asarray(b)
        outputs.extend([x + y, x - y, x * y, x / y])
        expected.extend([a + b, a - b, a * b, a / b])
    results = mosaic.evaluate(*outputs, backend="sonic", output_path=tmp_path)
    for result, reference in zip(results, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-6, strict=True)


@pytest.mark.parametrize("width", [8, 11])
def test_unary(tmp_path, width):
    values = np.linspace(-10, 10, num=3 * width, dtype=np.float32).reshape(3, width)
    values[0, :5] = [-np.inf, -0.0, 0.0, np.inf, np.nan]
    x = cnp.asarray(values)
    outputs = [cnp.abs(x), cnp.sqrt(x), cnp.exp(x), cnp.nn.relu(x), cnp.nn.silu(x), cnp.nn.gelu(x)]
    results = mosaic.evaluate(*outputs, backend="sonic", output_path=tmp_path)
    with np.errstate(invalid="ignore"):
        expected = [
            np.abs(values),
            np.sqrt(values),
            np.exp(values),
            np.maximum(values, 0),
            values / (1 + np.exp(-values)),
            values * (0.5 * (1 + erf(values / np.sqrt(2)))).astype(np.float32),
        ]
    for result, reference in zip(results, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-6, atol=5e-7, strict=True)


def test_vector_transcendentals(tmp_path):
    # Exercise the normal tail fit, exp range reduction, subnormals and overflow.
    limits = np.finfo(np.float32)
    threshold = np.log(limits.max)
    values = np.concatenate(
        [
            np.linspace(-8, 8, 65536, dtype=np.float32),
            np.linspace(-105, 90, 65536, dtype=np.float32),
            np.array(
                [limits.min, limits.max, -np.inf, np.inf, np.nan, -0.0, 0.0, limits.smallest_subnormal],
                dtype=np.float32,
            ),
            np.array(
                [-104, -103, -89, -88, np.nextafter(threshold, np.float32(0)), threshold, 89, 90],
                dtype=np.float32,
            ),
        ]
    )
    x = cnp.asarray(values)
    actual_exp, actual_silu, actual_gelu = mosaic.evaluate(
        cnp.exp(x), cnp.nn.silu(x), cnp.nn.gelu(x), backend="sonic", output_path=tmp_path
    )

    wide = values.astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        expected_exp = np.exp(wide).astype(np.float32)
        expected_silu = values / (1 + np.exp(-wide).astype(np.float32))
        expected_gelu = (wide * (0.5 * (1 + erf(wide / np.sqrt(2))))).astype(np.float32)
    np.testing.assert_array_max_ulp(actual_exp, expected_exp, maxulp=2)
    np.testing.assert_allclose(actual_silu, expected_silu, rtol=4e-7, atol=limits.smallest_subnormal, strict=True)
    np.testing.assert_allclose(actual_gelu, expected_gelu, rtol=2e-7, atol=1e-7, strict=True)


def test_projection_gelu_vector_and_tail(tmp_path):
    # The fused projection uses the widest available SIMD for the first 32
    # columns, followed by three scalar columns.
    bias = np.linspace(-7, 7, 35, dtype=np.float32)
    bias[:3] = bias[-3:] = [-np.inf, np.nan, np.inf]
    x = cnp.asarray(np.zeros((1, 1), dtype=np.float32))
    weights = cnp.asarray(np.zeros((1, bias.size), dtype=np.float32))
    result = mosaic.evaluate(cnp.nn.gelu(x @ weights + cnp.asarray(bias)), backend="sonic", output_path=tmp_path)
    with np.errstate(invalid="ignore"):
        expected = bias * (0.5 * (1 + erf(bias / np.sqrt(2)))).astype(np.float32)
    np.testing.assert_allclose(result, expected[None, :], rtol=2e-7, atol=1e-7, strict=True)
