"""Batch addressing shared by Mosaic CPU code generators."""

import codegen as c


def right_batch_index(batch, left_shape, right_shape):
    # The output batch index follows the left operand. A shared weight matrix
    # has no batch stride, whereas attention may use one matrix per batch/head.
    if not right_shape:
        return c.literal(0)
    if left_shape == right_shape:
        return batch
    if len(right_shape) > len(left_shape):
        raise ValueError("Cannot broadcast the right matrix to the left batch dimensions")

    # Right-align the batch axes and skip singleton dimensions.
    index = c.literal(0)
    left_stride = right_stride = 1
    for left, right in zip(reversed(left_shape), reversed(right_shape)):
        if right != 1:
            if right != left:
                raise ValueError(f"Incompatible matmul batch dimensions: {left_shape} and {right_shape}")
            coordinate = (batch % c.literal(left_stride * left)) / c.literal(left_stride)
            index = index + coordinate * c.literal(right_stride)
        left_stride *= left
        right_stride *= right
    return index
