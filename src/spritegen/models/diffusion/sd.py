"""Bausteine für Stable Diffusion 1.5 mit LoRA: Laden, Prompts, Latents, LoRA einsetzen, Erzeugen.

Die Gewichte kommen aus dem lokalen Hugging-Face-Cache (`download-models`). Alles hier arbeitet mit den Komponenten
einzeln (UNet, VAE, Text-Encoder), nicht mit einer Pipeline, damit Training und Erzeugen dieselben Schritte nutzen
und die Tests mit winzigen Zufallsmodellen laufen.
"""

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


@dataclass
class Components:
    vae: nn.Module
    unet: nn.Module
    text_encoder: nn.Module
    tokenizer: Any
    scheduler: Any  # Rauschplan des Trainings (DDPM)

    @property
    def scaling(self) -> float:
        return float(self.vae.config.scaling_factor)

    def to(self, device: torch.device) -> "Components":
        for module in (self.vae, self.unet, self.text_encoder):
            module.to(device)
        return self


def load_sd15(repo: str, unet_dtype: torch.dtype = torch.bfloat16, vae_dtype: torch.dtype = torch.float16) -> Components:
    """Lädt SD 1.5 aus dem Cache. UNet in `unet_dtype`, VAE und Text-Encoder in `vae_dtype`."""
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    kw = {"local_files_only": True}
    try:
        with warnings.catch_warnings():
            # diffusers reicht beim Laden der Konfiguration `local_dir_use_symlinks` an huggingface_hub weiter, das den
            # Parameter nicht mehr kennt und bei jedem Start warnt. Harmlos, sah im Terminal aber wie ein Fehler aus.
            warnings.filterwarnings("ignore", message=".*local_dir_use_symlinks.*", category=UserWarning)
            return Components(
                vae=AutoencoderKL.from_pretrained(repo, subfolder="vae", variant="fp16", torch_dtype=vae_dtype, **kw),
                unet=UNet2DConditionModel.from_pretrained(repo, subfolder="unet", variant="fp16", torch_dtype=unet_dtype, **kw),
                text_encoder=CLIPTextModel.from_pretrained(repo, subfolder="text_encoder", variant="fp16", torch_dtype=vae_dtype, **kw),
                tokenizer=CLIPTokenizer.from_pretrained(repo, subfolder="tokenizer", **kw),
                scheduler=DDPMScheduler.from_pretrained(repo, subfolder="scheduler", **kw),
            )
    except OSError as error:
        raise RuntimeError(f"{repo} liegt nicht im lokalen Cache. Zuerst `download-models` ausführen. "
                           f"(Ursache: {error})") from error


@torch.no_grad()
def encode_prompts(components: Components, prompts: list[str], device: torch.device) -> torch.Tensor:
    """Text-Embeddings [n, Länge, Dimension] der Prompts."""
    tokenizer = components.tokenizer
    ids = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length, truncation=True,
                    return_tensors="pt").input_ids
    return components.text_encoder(ids.to(device))[0]


def upscale(images: torch.Tensor, factor: int) -> torch.Tensor:
    """Sprites [n, 3, H, W] mit Nearest vergrößern, jedes Sprite-Pixel wird ein Block aus factor×factor Pixeln."""
    return torch.nn.functional.interpolate(images, scale_factor=factor, mode="nearest") if factor > 1 else images


@torch.no_grad()
def encode_latents(vae: nn.Module, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mittelwert und Standardabweichung der Latent-Verteilung von Bildern in [-1, 1]."""
    dist = vae.encode(images.to(next(vae.parameters()).dtype)).latent_dist
    return dist.mean, dist.std


def lora_config(model: dict):
    from peft import LoraConfig

    return LoraConfig(r=int(model["rank"]), lora_alpha=int(model["alpha"]), target_modules=list(model["target_modules"]),
                      init_lora_weights=True)


def add_lora(unet: nn.Module, model: dict) -> list[nn.Parameter]:
    """Setzt LoRA-Adapter in die Aufmerksamkeitsschichten ein. Nur sie sind danach trainierbar, in float32."""
    unet.requires_grad_(False)
    unet.add_adapter(lora_config(model))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()
    return params


def lora_state(unet: nn.Module) -> dict[str, torch.Tensor]:
    from peft import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(unet).items()}


def load_lora_state(unet: nn.Module, state: dict[str, torch.Tensor]) -> None:
    from peft import set_peft_model_state_dict

    result = set_peft_model_state_dict(unet, state)
    unexpected = getattr(result, "unexpected_keys", None)
    if unexpected:
        raise ValueError(f"Unerwartete LoRA-Schlüssel im Checkpoint: {unexpected[:3]}")


@torch.no_grad()
def sample_latents(unet, scheduler_config, cond, uncond, steps: int, cfg_scale: float, noise: torch.Tensor,
                   autocast_dtype: torch.dtype | None = None, known: torch.Tensor | None = None,
                   keep: torch.Tensor | None = None) -> torch.Tensor:
    """Erzeugt Latents mit DDIM und Classifier-Free-Guidance aus Startrauschen `noise` [n, 4, h, w].

    Inpainting ohne eigenes Inpainting-Modell: Mit `known` [n, 4, h, w] (Latents eines Bilds, schon mit dem
    Skalierungsfaktor des VAE) und `keep` [n oder 1, 1, h, w] (1 = vorgegeben, 0 = erzeugen) ersetzt jeder Schritt den
    vorgegebenen Bereich durch `known`, verrauscht auf den Zeitpunkt, bei dem das Entrauschen gerade steht, und zwar
    mit demselben Startrauschen. Nach dem letzten Schritt steht dort `known` selbst. Das Modell sieht so in jedem
    Schritt die Umgebung und setzt sie im freien Bereich fort.
    """
    from diffusers import DDIMScheduler

    if (known is None) != (keep is None):
        raise ValueError("known und keep gehören zusammen")
    scheduler = DDIMScheduler.from_config(scheduler_config)
    scheduler.set_timesteps(steps, device=noise.device)
    timesteps = scheduler.timesteps
    if known is not None:
        known, keep = known.float(), keep.float().to(noise.device)

    def blend(latents: torch.Tensor, t: torch.Tensor | None) -> torch.Tensor:
        if known is None:
            return latents
        target = known if t is None else scheduler.add_noise(known, noise, t.reshape(1).expand(len(known)))
        return keep * target + (1 - keep) * latents

    latents = blend(noise * scheduler.init_noise_sigma, timesteps[0])
    both = torch.cat([uncond.expand(len(noise), -1, -1), cond])
    enabled = autocast_dtype is not None and noise.device.type == "cuda"
    for i, t in enumerate(timesteps):
        inputs = scheduler.scale_model_input(torch.cat([latents, latents]), t)
        with torch.autocast(noise.device.type, dtype=autocast_dtype or torch.float32, enabled=enabled):
            pred = unet(inputs, t, encoder_hidden_states=both).sample
        pred_uncond, pred_cond = pred.float().chunk(2)
        latents = scheduler.step(pred_uncond + cfg_scale * (pred_cond - pred_uncond), t, latents).prev_sample
        latents = blend(latents, timesteps[i + 1] if i + 1 < len(timesteps) else None)
    return latents


@torch.no_grad()
def decode_latents(vae: nn.Module, scaling: float, latents: torch.Tensor, chunk: int = 2) -> np.ndarray:
    """Latents -> Bilder [n, H, W, 3] (uint8)."""
    out = []
    for part in latents.split(chunk):
        image = vae.decode((part / scaling).to(next(vae.parameters()).dtype)).sample.float().clamp(-1, 1)
        out.append(((image + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)
