"""Reconstruct the bunker facade with Spellcast's VAE in Diffusers on CPU.

The 256-pixel crop preserves the model's input scale. It contains the firing
slit and weathered concrete in the 1024-pixel hub reference. Supply the stock
Qwen 2.1 VAE config, the installed weights and the real hub output.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter


def reconstruct(source, config_file, weights):
    import torch
    from diffusers import AutoencoderKLQwenImage21
    from safetensors.torch import load_file

    torch.set_num_threads(3)
    with torch.device("meta"):
        model = AutoencoderKLQwenImage21.from_config(json.loads(config_file.read_text()))
    state = load_file(str(weights), device="cpu")
    model.load_state_dict(state, strict=True, assign=True)
    del state
    model = model.float().eval()
    with torch.inference_mode():
        pixels = torch.from_numpy(np.array(source)).permute(2, 0, 1)[None, :, None].float() / 127.5 - 1
        latent = model.encode(pixels).latent_dist.mode()
        decoded = model.decode(latent).sample
        if not (torch.isfinite(latent).all() and torch.isfinite(decoded).all()):
            raise ValueError("Nonfinite values in CPU VAE")
        pixels = ((decoded[0, :, 0].permute(1, 2, 0).clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(pixels.numpy())


def highpass(image):
    luma = np.asarray(image.convert("RGB")) @ [0.2126, 0.7152, 0.0722]
    return luma - gaussian_filter(luma, 1.2)


def compare(crops, output):
    fields = {name: highpass(im)[16:-16, 16:-16] for name, im in crops.items()}
    source = fields["Input"]
    hub_residual = fields["Hub HIP"] - source
    # The 64 x 64 figure patch within the 16-pixel analysis border.
    patch = (slice(88, 152), slice(58, 122))
    measures = {}
    for name, field in fields.items():
        result = {"phase_luma": [[float(field[y::2, x::2].mean()) for x in range(2)] for y in range(2)]}
        if name not in ("Input", "Hub HIP"):
            residual = field - source
            result["correlation_with_hub_residual"] = float(np.corrcoef(residual.ravel(), hub_residual.ravel())[0, 1])
            result["shown_patch_residual_correlation"] = float(np.corrcoef(
                residual[patch].ravel(), hub_residual[patch].ravel())[0, 1])
        measures[name] = result

    # Both rows show the same portion of each crop. A common gain in the
    # second row reveals texture without letting scene contrast set the scale.
    width = 320
    sheet = Image.new("RGB", (width * len(crops), 672), "#dddddd")
    draw = ImageDraw.Draw(sheet)
    for col, (name, im) in enumerate(crops.items()):
        x = col * width
        draw.text((x + 6, 5), name, fill="black")
        region = (74, 104, 138, 168)  # manager's 64-pixel crop at (330, 600) in the full image
        view = im.convert("RGB").crop(region)
        sheet.paste(view.resize((width, 320), Image.Resampling.NEAREST), (x, 24))
        detail = Image.fromarray(np.uint8(np.clip(128 + 3 * highpass(im), 0, 255))).crop(region)
        sheet.paste(detail.resize((width, 320), Image.Resampling.NEAREST), (x, 350))
    sheet.save(output / "compare.png")
    (output / "phase.json").write_text(json.dumps(measures, indent=2) + "\n")
    return measures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "hub", "config", "vae", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fork-crop", type=Path, help="Optional matching ggml CPU VAE control")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    box = (256, 496, 512, 752)
    with Image.open(args.input) as im:
        source = im.convert("RGBA").resize((1024, 1024), Image.Resampling.LANCZOS).crop(box)
    with Image.open(args.hub) as im:
        if im.size != (1024, 1024):
            raise ValueError("Expected the 1024-pixel hub result")
        hub = im.convert("RGBA").crop(box)
    control = reconstruct(source, args.config, args.vae)
    control.save(args.out / "diffusers-cpu.png")
    crops = {"Input": source, "Hub HIP": hub, "Diffusers CPU FP32": control}
    if args.fork_crop:
        with Image.open(args.fork_crop) as im:
            if im.size != source.size:
                raise ValueError("Expected the matching 256-pixel crop")
            crops["Fork CPU"] = im.convert("RGBA")
    print(json.dumps(compare(crops, args.out)))


if __name__ == "__main__":
    main()
