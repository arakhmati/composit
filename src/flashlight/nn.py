"""Mappings that use Composit's neural network operations and layers."""

import torch

import composit as cnp
from composit.nn import layers

aten = torch.ops.aten


def _linear(x, weight, bias=None):
    result = x @ cnp.transpose(weight, axes=(1, 0))
    return result if bias is None else result + bias


def _gelu(x, *, approximate="none"):
    if approximate != "none":
        raise NotImplementedError("only exact GELU is supported")
    return cnp.nn.gelu(x)


def _embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    if indices.rank != 2:
        raise NotImplementedError("embedding requires rank-2 indices")
    return cnp.nn.embedding(indices, weight)


def _attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, *, scale=None, enable_gqa=False):
    if attn_mask is not None or dropout_p or is_causal or scale is not None or enable_gqa:
        raise NotImplementedError("only unmasked attention with default scaling and no dropout is supported")
    return layers.scaled_dot_product_attention(query, key, value)


def _layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, cudnn_enable=True):
    axes = tuple(range(x.rank - len(normalized_shape), x.rank))
    return cnp.nn.layer_norm(x, 1 if weight is None else weight, 0 if bias is None else bias, axis=axes, epsilon=eps)


def _channel(x, param, default=None):
    # PyTorch broadcasts over channels, Composit broadcasts over trailing dimensions.
    shape = (1, x.shape[1]) + (1,) * (x.rank - 2)
    return default if param is None else cnp.reshape(param, shape)


def _group_norm(x, num_groups, weight=None, bias=None, eps=1e-5, cudnn_enabled=True):
    return layers.group_norm(
        x, _channel(x, weight, 1), _channel(x, bias, 0), channel_axis=1, num_groups=num_groups, epsilon=eps
    )


def _batch_norm(x, weight, bias, running_mean, running_var, momentum, eps):
    result = cnp.nn.batch_norm(
        x,
        _channel(x, running_mean),
        _channel(x, running_var),
        _channel(x, weight, 1),
        _channel(x, bias, 0),
        epsilon=eps,
    )
    # The inference graph selects the first of the native operator's three outputs.
    return (result,)


def _convolution(x, weight, bias=None, stride=None, padding=None, dilation=None, groups=1):
    if groups != 1 or (dilation and any(d != 1 for d in dilation)):
        raise NotImplementedError("grouped and dilated convolutions are unsupported")
    if x.rank != weight.rank:
        raise NotImplementedError("convolution requires a batch dimension")
    # Use Composit's channels-last kernel for both activations and filters.
    axes = (0, *range(2, x.rank), 1)
    output = cnp.nn.convolution(
        cnp.transpose(x, axes=axes),
        cnp.transpose(weight, axes=axes),
        channels_last=True,
        strides=tuple(stride) if stride else None,
        padding=tuple(padding) if padding else None,
    )
    if bias is not None:
        output = output + bias
    return cnp.transpose(output, axes=(0, x.rank - 1, *range(1, x.rank - 1)))


def _max_pool(x, kernel_size, stride=(), padding=(0, 0), dilation=(1, 1), ceil_mode=False):
    if x.rank != 4 or ceil_mode or any(d != 1 for d in dilation):
        raise NotImplementedError("max pooling requires batched 2D inputs, unit dilation and floor mode")
    return cnp.nn.max_pool(
        x,
        channels_last=False,
        kernel_size=tuple(kernel_size),
        strides=tuple(stride or kernel_size),
        padding=tuple(padding),
    )


def _avg_pool(
    x, kernel_size, stride=(), padding=(0, 0), ceil_mode=False, count_include_pad=True, divisor_override=None
):
    if x.rank != 4 or any(padding) or ceil_mode or divisor_override is not None:
        raise NotImplementedError(
            "average pooling requires batched 2D inputs without padding, ceil mode or divisor override"
        )
    return cnp.nn.average_pool(
        x, channels_last=False, kernel_size=tuple(kernel_size), strides=tuple(stride or kernel_size)
    )


def _adaptive_avg_pool(x, output_size):
    if tuple(output_size) != (1, 1):
        raise NotImplementedError("only global adaptive average pooling is supported")
    return cnp.mean(x, axis=(-2, -1), keepdims=True)


MAPPINGS = {
    aten.linear.default: _linear,
    aten.relu.default: cnp.nn.relu,
    aten.gelu.default: _gelu,
    aten.sigmoid.default: cnp.nn.sigmoid,
    aten.silu.default: cnp.nn.silu,
    aten.embedding.default: _embedding,
    aten.scaled_dot_product_attention.default: _attention,
    aten.layer_norm.default: _layer_norm,
    aten.group_norm.default: _group_norm,
    aten._native_batch_norm_legit_no_training.default: _batch_norm,
    aten.conv1d.default: _convolution,
    aten.conv2d.default: _convolution,
    aten.max_pool2d.default: _max_pool,
    aten.avg_pool2d.default: _avg_pool,
    aten.adaptive_avg_pool2d.default: _adaptive_avg_pool,
}
