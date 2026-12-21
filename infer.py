"""ASTRA-Score for one content reference, style reference and stylised image."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn.functional import cosine_similarity
from torchvision import transforms
from torchvision.models.vgg import make_layers

SCORE_SCALE = 1000.0
MODELS = Path(__file__).resolve().parent / "models"
TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class _Head(nn.Module):
    def __init__(self, width, state):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(width, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.2),
        )
        self.head = nn.Linear(256, 1)
        self.mean = state["znorm_mean"]
        self.std = state["znorm_std"]
        self.load_state_dict({k: v for k, v in state["model"].items() if not k.startswith("enc.")})

    def forward(self, features):
        return self.head(self.mlp(features)).item() * self.std + self.mean


class AstraScore:
    """Load once and return three preference scores on the ×1000 scale."""

    def __init__(self, device="cpu", models=MODELS):
        self.device = device
        # VGG11 through features.14. The same frozen weights occur in all three files.
        self.encoder = make_layers([64, "M", 128, "M", 256, 256, "M", 512, 512])
        self.heads = {}
        prefix = "enc.extractor.features."
        for name, width in (("content", 1025), ("style", 3842), ("overall", 4867)):
            path = Path(models) / f"{name}.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["head"] != name or state["vit"] != "vgg11":
                raise ValueError(f"Unexpected ASTRA-Score checkpoint: {path}")
            weights = {k.removeprefix(prefix): v for k, v in state["model"].items()
                       if k.startswith(prefix)}
            if not self.heads:
                self.encoder.load_state_dict(weights)
            elif any(not torch.equal(v, weights[k]) for k, v in self.encoder.state_dict().items()):
                raise ValueError(f"Inconsistent VGG11 weights: {path}")
            self.heads[name] = _Head(width, state).eval().to(device)
        self.encoder.eval().to(device)

    def _features(self, path):
        with Image.open(path) as image:
            x = TRANSFORM(image.convert("RGB")).unsqueeze(0).to(self.device)
        style = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in (1, 4, 9, 14):
                style.extend([x.mean((2, 3)), x.std((2, 3), unbiased=False)])
        return x.mean((2, 3)), torch.cat(style, dim=1)

    @torch.inference_mode()
    def __call__(self, content, style, stylised):
        c, _ = self._features(content)
        _, s = self._features(style)
        gc, gs = self._features(stylised)
        content_features = torch.cat([
            (gc - c).abs(), gc * c, cosine_similarity(gc, c).unsqueeze(1)
        ], dim=1)
        diff = gs - s
        style_features = torch.cat([
            diff.abs(), gs * s, diff.abs().mean(1, keepdim=True),
            (diff * diff).mean(1, keepdim=True)
        ], dim=1)
        raw_scores = {
            "content": self.heads["content"](content_features),
            "style": self.heads["style"](style_features),
            "overall": self.heads["overall"](torch.cat([content_features, style_features], dim=1)),
        }
        return {name: value * SCORE_SCALE for name, value in raw_scores.items()}


def score(content, style, stylised, device="cpu"):
    return AstraScore(device=device)(content, style, stylised)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("content", "style", "stylised"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cpu")
    print(json.dumps(score(**vars(parser.parse_args())), indent=2, allow_nan=False))
