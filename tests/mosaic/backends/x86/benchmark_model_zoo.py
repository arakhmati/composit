"""Compare warmed Mosaic and eager PyTorch inference at matching CPU thread counts."""

import argparse
import os
from functools import partial
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import diffusers
import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50
from transformers import BertForQuestionAnswering

import composit as cnp
from model_zoo import bert, resnet
from model_zoo.stable_diffusion import autoencoder_kl
import mosaic


def as_parameters(arrays):
    return {name: cnp.asarray(array, name=name) for name, array in arrays.items()}


def make_bert(*, small, question_answering):
    layers, heads, head_size, vocab_size = (2, 2, 8, 32) if small else (12, 12, 64, 30522)
    config = bert.create_bert_config(layers, heads, head_size, vocab_size)
    config.layer_norm_eps = 1e-5  # Match composit.nn.layers.layer_norm.
    reference = BertForQuestionAnswering(config).eval()
    ids = torch.randint(1, vocab_size, (2, 7) if small else (1, 128))
    token_types = torch.randint(0, 2, ids.shape)
    if small:
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 0]])
    else:
        mask = torch.ones_like(ids)
        mask[:, -14:] = 0

    weights = bert.convert_parameters_to_numpy(reference)
    parameters = as_parameters({name.removeprefix("bert."): value for name, value in weights.items()})
    # Composit expects a broadcastable additive mask. Transformers expands the binary mask in forward.
    additive_mask = (1 - mask[:, None, None, :]).float() * torch.finfo(torch.float32).min
    build = bert.bert_for_question_answering if question_answering else bert.bert
    model = build(
        cnp.asarray(ids.numpy(), name="input_ids"),
        cnp.asarray(token_types.numpy(), name="token_type_ids"),
        cnp.asarray(additive_mask.numpy(), name="attention_mask"),
        parameters,
        num_encoders=layers,
        head_size=head_size,
    )
    module = reference if question_answering else reference.bert
    return model, parameters, partial(module, ids, attention_mask=mask, token_type_ids=token_types)


def make_resnet50(*, small):
    reference = resnet50(weights=None if small else ResNet50_Weights.IMAGENET1K_V1).eval()
    size = 64 if small else 224
    image = torch.randn(1, 3, size, size)
    parameters = as_parameters(resnet.convert_parameters_to_numpy(reference, channels_last=True))
    model = resnet.resnet(cnp.asarray(image.numpy(), name="image"), parameters, channels_last=True)
    return model, parameters, partial(reference, image)


def make_vae_decoder(*, small):
    size = 16 if small else 512
    reference = diffusers.AutoencoderKL(
        sample_size=size,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(32, 64, 128, 128) if small else (128, 256, 512, 512),
        layers_per_block=2,
    ).decoder.eval()
    latents = torch.randn(1, 4, size // 8, size // 8)
    parameters = as_parameters(autoencoder_kl.convert_parameters_to_numpy(reference, channels_last=True))
    model = autoencoder_kl.decoder(cnp.asarray(latents.numpy(), name="latents"), parameters, channels_last=True)
    return model, parameters, partial(reference, latents)


MODELS = {
    "bert": partial(make_bert, question_answering=False),
    "qa": partial(make_bert, question_answering=True),
    "resnet50": make_resnet50,
    "vae": make_vae_decoder,
}


def build_case(name, *, small):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0 if small else 11)
        return MODELS[name](small=small)


def as_numpy(output):
    if hasattr(output, "start_logits"):
        return torch.stack((output.start_logits, output.end_logits), dim=-1).numpy()
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state.numpy()
    return output.numpy()


def measure(forward, warmups, repeats):
    for _ in range(warmups):
        forward()
    times = []
    outputs = []
    for _ in range(repeats):
        start = perf_counter_ns()
        output = forward()
        times.append((perf_counter_ns() - start) / 1e6)
        outputs.append(output)
    return outputs, median(times)


@torch.inference_mode()
def compare(name, small, threads, backend="x86", compare_unfused=False):
    torch.set_num_threads(1)
    model, parameters, reference = build_case(name, small=small)
    warmups, repeats = (1, 3) if name == "vae" and not small else (3, 17)
    serial = None
    # On Windows a loaded DLL stays locked in the compilation cache.
    with TemporaryDirectory(ignore_cleanup_errors=os.name == "nt") as directory:
        # Benchmark serial first if requested. Retain only its output for comparison.
        for count in sorted(set(threads)):
            torch.set_num_threads(count)
            results, torch_ms = measure(reference, warmups, repeats)
            # Scope the compiled callable and its worker pool to this measurement.
            options = dict(
                output_path=Path(directory),
                constants=parameters.values(),
                num_threads=count,
                backend=backend,
            )
            outputs, native_ms = measure(mosaic.compile(model, **options), warmups, repeats)
            extra = ""
            if compare_unfused:
                unfused, unfused_ms = measure(mosaic.compile(model, fuse_kernels=False, **options), warmups, repeats)
                for actual, result in zip(unfused, results, strict=True):
                    np.testing.assert_allclose(
                        actual, as_numpy(result), rtol=1e-5, atol=1e-4, equal_nan=False, strict=True
                    )
                extra = f" unfused_ms={unfused_ms:.4f} fusion_speedup={unfused_ms / native_ms:.3f}"
            error = 0.0
            for actual, result in zip(outputs, results, strict=True):
                expected = as_numpy(result)
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-4, equal_nan=False, strict=True)
                if serial is not None:
                    np.testing.assert_allclose(actual, serial, rtol=1e-5, atol=1e-4, equal_nan=False, strict=True)
                error = max(error, np.max(np.abs(actual - expected)))
            if count == 1:
                serial = outputs[0]
            print(
                f"model={name} threads={count} runs={repeats} mosaic_ms={native_ms:.4f} "
                f"pytorch_ms={torch_ms:.4f} mosaic_speedup={torch_ms / native_ms:.3f} max_error={error:.3g}{extra}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("x86", "sonic"), default="x86", help="Mosaic kernel backend")
    parser.add_argument(
        "--compare-unfused", action="store_true", help="Also time the selected backend with kernel fusion disabled"
    )
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4], help="Thread counts for both backends")
    parser.add_argument("--small", action="store_true", help="Use the small, offline integration-test shapes")
    args = parser.parse_args()
    if min(args.threads) < 1:
        parser.error("Thread counts must be positive")
    torch.set_num_interop_threads(1)
    print(f"Mosaic ({args.backend}), PyTorch {torch.__version__}, FP32 CPU inference, median latency", flush=True)
    for name in args.models:
        compare(name, args.small, args.threads, backend=args.backend, compare_unfused=args.compare_unfused)


if __name__ == "__main__":
    main()
