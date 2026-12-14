from __future__ import annotations

import argparse
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
DEFAULT_NEG = "blurry, low quality, watermark, text"


def resolve_device() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def generate_pair(
    pipe: StableDiffusionPipeline,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    device: str,
    lora_dir: Path,
    out_dir: Path,
    prefix: str,
) -> None:
    gen_a = torch.Generator(device=device).manual_seed(seed)
    img_a = pipe(
        prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=steps,
        generator=gen_a,
    ).images[0]
    path_a = out_dir / f"{prefix}_A_base.png"
    img_a.save(path_a)
    print(f"Guardado {path_a}")

    pipe.load_lora_weights(str(lora_dir))
    try:
        gen_b = torch.Generator(device=device).manual_seed(seed)
        img_b = pipe(
            prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            generator=gen_b,
        ).images[0]
        path_b = out_dir / f"{prefix}_B_lora.png"
        img_b.save(path_b)
        print(f"Guardado {path_b}")
    finally:
        pipe.unload_lora_weights()


def parse_args() -> argparse.Namespace:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--prompt2", default="")
    parser.add_argument("--negative-prompt", default=DEFAULT_NEG)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--lora-dir", type=Path, default=base_dir / "modelo_lora")
    parser.add_argument("--out-dir", type=Path, default=base_dir)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.lora_dir.exists():
        print(f"No existe {args.lora_dir}")
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device, dtype = resolve_device()

    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)

    generate_pair(
        pipe=pipe,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        steps=args.steps,
        device=device,
        lora_dir=args.lora_dir,
        out_dir=args.out_dir,
        prefix="comparacion",
    )

    if args.prompt2.strip():
        generate_pair(
            pipe=pipe,
            prompt=args.prompt2,
            negative_prompt=args.negative_prompt,
            seed=args.seed,
            steps=args.steps,
            device=device,
            lora_dir=args.lora_dir,
            out_dir=args.out_dir,
            prefix="comparacion_2",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
