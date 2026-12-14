from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    Image = None

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_EXAMPLES = 12
MIN_SIDE = 512


def find_images(dataset_dir: Path) -> list[Path]:
    return sorted(
        p for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def create_template(dataset_dir: Path, overwrite: bool = False) -> int:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    meta_path = dataset_dir / "metadata.jsonl"
    if meta_path.exists() and not overwrite:
        print(f"Ya existe {meta_path}")
        return 1

    images = find_images(dataset_dir)
    if not images:
        print(f"No se encontraron imágenes en {dataset_dir}")
        return 1

    with meta_path.open("w", encoding="utf-8") as f:
        for img in images:
            row = {"file_name": img.name, "text": ""}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Creado {meta_path} ({len(images)} imágenes)")
    return 0


def check_image_resolution(img_path: Path) -> str | None:
    if Image is None:
        return None
    with Image.open(img_path) as im:
        width, height = im.size
    if min(width, height) < MIN_SIDE:
        return f"{img_path.name}: {width}x{height} (< {MIN_SIDE}px)"
    return None


def validate_dataset(dataset_dir: Path) -> bool:
    meta_path = dataset_dir / "metadata.jsonl"
    if not meta_path.exists():
        print(f"Falta {meta_path}")
        return False

    errors: list[str] = []
    warnings: list[str] = []
    valid_rows = 0

    with meta_path.open(encoding="utf-8") as f:
        for idx, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"Línea {idx}: JSON inválido ({exc})")
                continue

            file_name = row.get("file_name", "")
            caption = row.get("text", "")
            if not file_name or "/" in file_name or "\\" in file_name:
                errors.append(f"Línea {idx}: file_name inválido: {file_name!r}")
                continue

            img_path = dataset_dir / file_name
            if not img_path.exists():
                errors.append(f"Línea {idx}: no existe {img_path}")
                continue

            if not isinstance(caption, str) or not caption.strip():
                errors.append(f"Línea {idx} ({file_name}): caption vacío")
                continue

            res_warn = check_image_resolution(img_path)
            if res_warn:
                warnings.append(res_warn)
            valid_rows += 1

    if valid_rows < MIN_EXAMPLES:
        warnings.append(f"Solo hay {valid_rows} ejemplos válidos (recomendado >= {MIN_EXAMPLES})")

    for warn in warnings:
        print(f"AVISO: {warn}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}")
        return False

    print(f"Dataset válido: {valid_rows} imágenes")
    return True


def build_zip(dataset_dir: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for item in sorted(dataset_dir.iterdir()):
            if item.is_file() and (item.name == "metadata.jsonl" or item.suffix.lower() in IMAGE_EXTENSIONS):
                zf.write(item, arcname=f"dataset/{item.name}")
    print(f"Creado {zip_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).resolve().parent / "dataset")
    parser.add_argument("--crear-plantilla", action="store_true")
    parser.add_argument("--sobrescribir", action="store_true")
    parser.add_argument("--validar", action="store_true")
    parser.add_argument("--zip", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.crear_plantilla:
        return create_template(args.dataset_dir, overwrite=args.sobrescribir)

    if args.validar or args.zip:
        if not validate_dataset(args.dataset_dir):
            return 1
        if args.zip:
            build_zip(args.dataset_dir, args.dataset_dir.parent / "dataset.zip")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
