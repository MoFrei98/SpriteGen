"""Winzige Zufallsmodelle in der Form von Stable Diffusion (CPU, keine echten Gewichte) und Testdaten dazu."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from spritegen.models.diffusion.sd import Components

CLASSES = ["wiese", "wald"]
SIZE, UPSCALE = 16, 2  # 16-px-Sprites, 32 px für den winzigen VAE (Faktor 2 -> Latents 16×16)


class FakeTokenizer:
    model_max_length = 8

    def __call__(self, texts, padding=None, max_length=None, truncation=None, return_tensors=None):
        ids = torch.zeros(len(texts), self.model_max_length, dtype=torch.long)
        for i, text in enumerate(texts):
            for j, word in enumerate(text.replace(",", " ").split()[: self.model_max_length]):
                ids[i, j] = sum(map(ord, word)) % 60 + 1
        return SimpleNamespace(input_ids=ids)


def tiny_components(seed: int = 0) -> Components:
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(seed)
    vae = AutoencoderKL(in_channels=3, out_channels=3, down_block_types=["DownEncoderBlock2D"] * 2,
                        up_block_types=["UpDecoderBlock2D"] * 2, block_out_channels=[8, 16], latent_channels=4,
                        norm_num_groups=4, layers_per_block=1, sample_size=32)
    unet = UNet2DConditionModel(sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
                                block_out_channels=(8, 16), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=16,
                                attention_head_dim=2, norm_num_groups=4)
    text = CLIPTextModel(CLIPTextConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                        num_attention_heads=2, max_position_embeddings=8, projection_dim=16))
    return Components(vae, unet, text, FakeTokenizer(), DDPMScheduler(num_train_timesteps=50))


def make_tiles(root: Path, per_class=(6, 6), seed=0):
    rng = np.random.default_rng(seed)
    for name, count in zip(CLASSES, per_class):
        (root / name).mkdir(parents=True, exist_ok=True)
        for i in range(count):
            pixels = rng.integers(0, 256, (SIZE, SIZE, 4), dtype=np.uint8)
            pixels[..., 3] = 255
            Image.fromarray(pixels, "RGBA").save(root / name / f"{name}_{i}.png")


def base_config(root: Path) -> dict:
    return {
        "data": {"root": str(root / "data"), "shape": "square", "classes": None, "image_size": None, "file_list": None},
        "model": {"base": "tiny", "dtype": "float32", "vae_dtype": "float32", "upscale": UPSCALE, "rank": 4, "alpha": 4,
                  "target_modules": ["to_k", "to_q", "to_v", "to_out.0"]},
        "captions": {"wiese": "pixeltile, meadow", "wald": "pixeltile, forest"},
        "train": {"seed": 0, "batch_size": 4, "total_steps": 12, "lr": 1e-3, "warmup_steps": 3, "weight_decay": 0.01,
                  "max_grad_norm": 1.0, "class_balanced": True},
        "sample": {"per_class": 3, "steps": 3, "cfg": 3.0, "negative": ""},
        "runner": {"log_every": 1, "sample_every": 6, "ckpt_every": 4, "ckpt_minutes": 1000, "keep_ckpts": 2,
                   "snapshot_every": 6, "poll_every": 1},
    }
