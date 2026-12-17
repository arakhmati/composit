import diffusers
import numpy as np
import torch


import composit as cnp
from model_zoo.stable_diffusion.autoencoder_kl import decoder, convert_parameters_to_numpy


def test_torch_vs_composit():
    # Keep all four decoder stages and shortcut convolutions with fewer channels for CPU testing.
    channels_last = True
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        torch_model = diffusers.AutoencoderKL(
            sample_size=16,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(32, 64, 128, 128),
            layers_per_block=2,
        ).eval()
        latents = torch.randn(1, torch_model.config.latent_channels, 2, 2)

    torch_decoder = torch_model.decoder
    with torch.no_grad():
        torch_output = torch_decoder(latents).numpy()

    parameters = {
        name: cnp.asarray(value, name)
        for name, value in convert_parameters_to_numpy(torch_decoder, channels_last).items()
    }

    latents_var = cnp.asarray(latents.numpy(), name="latents")
    model = decoder(latents_var, parameters, channels_last=channels_last)

    output = cnp.nn.evaluate(model)

    assert output.shape == torch_output.shape == (1, 3, 16, 16)
    np.testing.assert_allclose(output, torch_output, atol=1e-4, rtol=1e-5, equal_nan=False)
