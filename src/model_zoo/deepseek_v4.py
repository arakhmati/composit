"""DeepSeek-V4-Pro decoder layer 0, with four residual streams per token.

The PyTorch reference evaluates a full sequence from position zero. It
recomputes the causal context independently of the Sonic KV cache.

Dimensions and equations
https://github.com/tenstorrent/tt-metal/blob/main/models/demos/deepseek_v3_d_p/reference/deepseek_v4_pro_config.py
https://github.com/tenstorrent/tt-metal/blob/main/models/demos/deepseek_v3_d_p/reference/deepseek_v4/block.py
https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v4/modeling_deepseek_v4.py
"""

import numpy as np

HIDDEN = 7168
INTERMEDIATE = 3072
HEADS, HEAD_DIM = 128, 512
Q_RANK, O_RANK, GROUPS = 1536, 1024, 16
WINDOW = 128
ROTARY_DIM = 64
EXPERTS = 384
STREAMS = 4
EPS = 1e-6


class DecoderLayer:
    """V4-Pro layer zero with persistent request slots and token-dependent routing.

    Pass this stateful model to mosaic.compile. Weights and the routing table
    are bound by the resulting session, once for all prefill and decode steps.
    """


def sample(seed=11, *, compression=False):
    """Generate FP32 inputs and [in, out] projections for the active experts only."""
    rng = np.random.default_rng(seed)

    def normal(*shape, std=1.0):
        values = rng.standard_normal(shape, dtype=np.float32)
        values *= std
        return values

    def gain(size):
        return rng.uniform(0.5, 1.5, size).astype(np.float32)

    def projection(*shape):
        return normal(*shape, std=shape[-2] ** -0.5)

    # One synthetic hash table row spanning all four 96-expert partitions.
    ids = (0, 95, 96, 192, 288, 383)
    x = normal(STREAMS, HIDDEN)
    weights = {}
    mix_size = STREAMS * (2 + STREAMS)
    for site in ("attn", "ffn"):
        weights[f"{site}_fn"] = normal(STREAMS * HIDDEN, mix_size, std=0.02)
        weights[f"{site}_base"] = normal(mix_size, std=0.1)
        weights[f"{site}_scale"] = gain(3)
        weights[f"{site}_norm"] = gain(HIDDEN)
    weights.update(
        q_a=projection(HIDDEN, Q_RANK),
        q_norm=gain(Q_RANK),
        q_b=projection(Q_RANK, HEADS * HEAD_DIM),
        kv=projection(HIDDEN, HEAD_DIM),
        kv_norm=gain(HEAD_DIM),
        sinks=normal(HEADS),
        o_a=projection(GROUPS, HEADS * HEAD_DIM // GROUPS, O_RANK),
        o_b=projection(GROUPS * O_RANK, HIDDEN),
        router=projection(HIDDEN, EXPERTS),
    )
    for name in ("shared", *(f"expert_{i}" for i in ids)):
        weights[f"{name}_gate"] = projection(HIDDEN, INTERMEDIATE)
        weights[f"{name}_up"] = projection(HIDDEN, INTERMEDIATE)
        weights[f"{name}_down"] = projection(INTERMEDIATE, HIDDEN)
    if compression:
        weights.update(
            compress_kv=projection(HIDDEN, HEAD_DIM),
            compress_gate=projection(HIDDEN, HEAD_DIM),
            compress_bias=normal(WINDOW, HEAD_DIM, std=0.1),
            compress_norm=gain(HEAD_DIM),
        )
    return x, weights, ids


def rope_frequencies():
    """Layer-zero YaRN frequencies for the final 32 interleaved pairs of each head."""
    theta, factor, original_length = 160000.0, 16.0, 65536
    pairs = ROTARY_DIM // 2

    def correction(rotations):
        return pairs * np.log(original_length / (2 * np.pi * rotations)) / np.log(theta)

    low, high = np.floor(correction(32)), np.ceil(correction(1))
    index = np.arange(pairs)
    ramp = np.clip((index - low) / (high - low), 0, 1)
    return ((1 - ramp + ramp / factor) * theta ** (-index / pairs)).astype(np.float32)


def reference(x, weights, ids):
    """Run the first-token block in eager PyTorch and return its four FP32 streams."""
    if x.shape != (STREAMS, HIDDEN) or x.dtype != np.float32:
        raise ValueError(f"Expected float32 streams of shape {(STREAMS, HIDDEN)}")
    return reference_sequence(x[None], weights, ids)[0]


def reference_sequence(x, weights, ids):
    """Evaluate one causal sequence with a shared hash row or one row per token.

    The input and output have shape [tokens, 4, 7168]. Sequences with a
    complete 128-token group need the weights from sample(compression=True).
    """
    import torch
    import torch.nn.functional as F

    if x.ndim != 3 or x.shape[1:] != (STREAMS, HIDDEN) or x.dtype != np.float32 or not len(x):
        raise ValueError(f"Expected float32 streams of shape (tokens, {STREAMS}, {HIDDEN}) with at least one token")
    length = len(x)
    rows = np.asarray(ids)
    if rows.shape == (6,):
        rows = np.broadcast_to(rows, (length, 6))
    if (
        rows.shape != (length, 6)
        or rows.dtype.kind not in "iu"
        or np.any(rows < 0)
        or np.any(rows >= EXPERTS)
        or np.any(np.diff(np.sort(rows), axis=-1) == 0)
    ):
        raise ValueError("Expected six distinct hash-selected expert IDs in [0, 384) per token")
    experts = torch.tensor(rows, dtype=torch.long)
    w = {name: torch.from_numpy(value) for name, value in weights.items()}

    def rms(tensor, gain=None):
        return F.rms_norm(tensor, (tensor.shape[-1],), gain, eps=EPS)

    def sublayer(streams, site, transform):
        logits = rms(streams.flatten(1)) @ w[f"{site}_fn"]
        sizes = (STREAMS, STREAMS, STREAMS**2)
        pre, post, blend = (
            value * scale + bias
            for value, scale, bias in zip(
                logits.split(sizes, dim=-1), w[f"{site}_scale"], w[f"{site}_base"].split(sizes)
            )
        )
        collapsed = ((pre.sigmoid() + EPS).unsqueeze(1) @ streams).squeeze(1)
        update = transform(rms(collapsed, w[f"{site}_norm"]))

        # Sinkhorn starts with a row softmax. Each column is one output stream.
        blend = blend.reshape(length, STREAMS, STREAMS).softmax(dim=-1) + EPS
        for step in range(20):
            if step:
                blend = blend / (blend.sum(dim=-1, keepdim=True) + EPS)
            blend = blend / (blend.sum(dim=-2, keepdim=True) + EPS)
        return blend.transpose(1, 2) @ streams + 2 * post.sigmoid().unsqueeze(-1) * update.unsqueeze(1)

    def rotate(tensor, phase):
        pairs = torch.view_as_complex(tensor[..., -ROTARY_DIM:].unflatten(-1, (-1, 2)))
        rotated = torch.view_as_real(pairs * phase).flatten(-2)
        return torch.cat((tensor[..., :-ROTARY_DIM], rotated), dim=-1)

    def attention(hidden):
        angles = torch.arange(length)[:, None] * torch.from_numpy(rope_frequencies())
        phase = torch.polar(torch.ones_like(angles), angles)
        latent = rms(hidden @ w["q_a"], w["q_norm"])
        q = rotate(rms((latent @ w["q_b"]).reshape(length, HEADS, HEAD_DIM)), phase[:, None])
        kv = rotate(rms(hidden @ w["kv"], w["kv_norm"]), phase)

        # HCA pools each completed group with a separate softmax per feature.
        # The pooled vector uses the rotary position of the first token in its group.
        complete = length // WINDOW * WINDOW
        compressed = kv[:0]
        if complete:
            values = (hidden[:complete] @ w["compress_kv"]).reshape(-1, WINDOW, HEAD_DIM)
            gates = (hidden[:complete] @ w["compress_gate"]).reshape_as(values) + w["compress_bias"]
            pooled = (values * gates.softmax(dim=1)).sum(dim=1)
            compressed = rotate(rms(pooled, w["compress_norm"]), phase[:complete:WINDOW])

        attended = torch.empty_like(q)
        for i in range(length):
            stop = i + 1
            recent = kv[max(0, stop - WINDOW) : stop]
            context = torch.cat((recent, compressed[: stop // WINDOW]))
            scores = (q[i] @ context.T) * HEAD_DIM**-0.5
            logits = torch.cat((scores, w["sinks"][:, None]), dim=-1)
            attended[i] = logits.softmax(dim=-1)[:, :-1] @ context

        # The same rotated KV serves as both key and value. Undo the query
        # position's rotation before the grouped output projection.
        grouped = rotate(attended, phase[:, None].conj()).reshape(length, GROUPS, -1)
        projected = torch.bmm(grouped.transpose(0, 1), w["o_a"]).transpose(0, 1)
        return projected.flatten(1) @ w["o_b"]

    def moe(hidden):
        def expert(inputs, name):
            gate = (inputs @ w[f"{name}_gate"]).clamp(max=10)
            up = (inputs @ w[f"{name}_up"]).clamp(-10, 10)
            return (F.silu(gate) * up) @ w[f"{name}_down"]

        scores = F.softplus(hidden @ w["router"]).sqrt().gather(1, experts)
        routing = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
        result = expert(hidden, "shared")
        for index in experts.unique().tolist():
            tokens, slots = torch.where(experts == index)
            result[tokens] += routing[tokens, slots, None] * expert(hidden[tokens], f"expert_{index}")
        return result

    with torch.inference_mode():
        streams = sublayer(torch.from_numpy(x), "attn", attention)
        return sublayer(streams, "ffn", moe).numpy()
