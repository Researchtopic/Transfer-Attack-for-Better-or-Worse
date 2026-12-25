"""Plot clean and augmented CLIP image embeddings in a shared PCA space per image."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

if __package__:
    from .transform_image import AIP, BC, DIM, SIA, SIM, TIM, Admix, crop_resize, render_typos
else:
    from transform_image import AIP, BC, DIM, SIA, SIM, TIM, Admix, crop_resize, render_typos

ROOT = Path(__file__).resolve().parents[1]
COLORS = {
    "ORIGIN": "#000000", "DIM": "#9C755F", "BC": "#0077B6", "SIM": "#CC79A7",
    "SIA": "#579E62", "TIM": "#269DA8", "Admix": "#4C78A8", "AIP": "#8064A2",
    "TATM": "#FF7F00", "J-TIP": "#E41A1C",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True, help="Clean image directory")
    parser.add_argument("--image-ids", nargs="+", required=True, help="Image names without extensions")
    parser.add_argument("--nouns", type=Path, required=True, help="One JSON string per line")
    parser.add_argument("--patch-dir", type=Path, required=True, help="J-TIP patch image directory")
    parser.add_argument("--font", type=Path, required=True, help="Font file for text overlays")
    parser.add_argument("--model", default="openai/clip-vit-large-patch14-336")
    parser.add_argument("--samples", type=int, default=400, help="Augmentations per method")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "semantic_visualization_including_origin")
    args = parser.parse_args()
    if min(args.samples, args.batch_size) < 1:
        parser.error("--samples and --batch-size must be positive")
    return args


def image_paths(folder):
    paths = sorted(p for p in folder.iterdir() if p.is_file()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise ValueError(f"No images in {folder}")
    return paths


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def augmentations(clean, patches, nouns, font):
    def tatm(image):
        return render_typos(image, random.sample(nouns, 3), str(font), 15, (255, 255, 255))

    def jtip(image):
        patch = crop_resize(read_rgb(random.choice(patches)), image.width)
        return tatm(AIP(image, [patch]))

    return {
        "TATM": tatm, "DIM": DIM, "BC": BC, "SIM": SIM, "SIA": SIA, "TIM": TIM,
        "Admix": lambda image: Admix(image, read_rgb(random.choice(clean))),
        "AIP": lambda image: AIP(image, [read_rgb(random.choice(clean))]),
        "J-TIP": jtip,
    }


@torch.inference_mode()
def embeddings(image, methods, processor, model, samples, batch_size):
    def encode(images):
        pixels = processor(images=images, return_tensors="pt").pixel_values.to(model.device)
        features = model(pixel_values=pixels).image_embeds
        return torch.nn.functional.normalize(features, dim=-1).cpu().numpy()

    groups = {}
    for name, transform in methods.items():
        batches = []
        for start in range(0, samples, batch_size):
            count = min(batch_size, samples - start)
            batches.append(encode([transform(image.copy()) for _ in range(count)]))
        groups[name] = np.vstack(batches)
    # Preserve the original clean sample weight when fitting the scaler and PCA.
    groups["ORIGIN"] = np.repeat(encode([image]), samples, axis=0)
    return groups


def plot_pca(groups, output):
    features = StandardScaler().fit_transform(np.vstack(list(groups.values())))
    points = PCA(n_components=2).fit_transform(features)
    boundaries = np.cumsum([len(group) for group in groups.values()])[:-1]
    series = dict(zip(groups, np.split(points, boundaries)))
    fig = Figure(figsize=(12, 8))
    ax = fig.subplots()
    for name, color in COLORS.items():
        origin = name == "ORIGIN"
        xy = series[name][:1] if origin else series[name]
        ax.scatter(*xy.T, color=color, label=name, edgecolors="white", linewidths=0.75,
                   s=500 if origin else 60, marker="*" if origin else "o", zorder=3 if origin else 1)
    ax.set_xlabel("Principal Component 1", fontsize=25)
    ax.set_ylabel("Principal Component 2", fontsize=25)
    ax.tick_params(labelsize=20)
    ax.legend(loc="upper right", fontsize=16, shadow=True, handletextpad=0.4)
    for suffix in [".png", ".pdf"]:
        fig.savefig(output.with_suffix(suffix), bbox_inches="tight", dpi=300)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    clean = image_paths(args.image_dir)
    paths = {p.stem: p for p in clean}
    targets = [paths[key] for key in args.image_ids]
    with args.nouns.open(encoding="utf-8") as file:
        nouns = [json.loads(line) for line in file if line.strip()]
    if not args.font.is_file():
        raise FileNotFoundError(args.font)
    methods = augmentations(clean, image_paths(args.patch_dir), nouns, args.font)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = CLIPImageProcessor.from_pretrained(args.model)
    model = CLIPVisionModelWithProjection.from_pretrained(args.model).to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in targets:
        groups = embeddings(read_rgb(path), methods, processor, model, args.samples, args.batch_size)
        plot_pca(groups, args.output_dir / f"multi_pca_visualization_{path.stem}")


if __name__ == "__main__":
    main()
