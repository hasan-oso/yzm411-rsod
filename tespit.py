"""Eğitilmiş modeli yeni bir görüntüde çalıştırır.

Kullanım:
    python tespit.py goruntu.jpg
    python tespit.py goruntu.jpg --model C --esik 0.5
Model tanımları YZM411_RSOD.ipynb ile aynıdır.
"""
import argparse

import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.transforms.functional import pil_to_tensor

CLASSES = ["aircraft", "oiltank", "playground", "overpass"]
COLORS = ["red", "yellow", "cyan", "magenta"]
# anchor boyutları ve doğrulamada seçilen güven eşikleri
MODELS = {"A": {"anchors": (16, 32, 64, 128, 256), "esik": 0.75},
          "B": {"anchors": (16, 32, 64, 128, 256), "esik": 0.45},
          "C": {"anchors": (8, 16, 32, 64, 128), "esik": 0.65}}


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, stride=1, padding=1, bias=False),
                         nn.GroupNorm(8, o), nn.ReLU(inplace=True))


class BackboneA(nn.Module):
    out_channels = 256

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), nn.MaxPool2d(2),
            conv_block(32, 64), nn.MaxPool2d(2),
            conv_block(64, 128), nn.MaxPool2d(2),
            conv_block(128, 256), nn.MaxPool2d(2),
            conv_block(256, 256))

    def forward(self, x):
        return self.features(x)


class BackboneB(BackboneA):
    def __init__(self):
        super().__init__()
        self.fuse = nn.Conv2d(512, 256, kernel_size=1)

    def forward(self, x):
        shallow = self.features[:7](x)
        deep = self.features[7:](shallow)
        deep = F.interpolate(deep, size=shallow.shape[-2:], mode="nearest")
        return F.relu(self.fuse(torch.cat([shallow, deep], 1)))


def build(name):
    backbone = BackboneA() if name == "A" else BackboneB()
    anchors = AnchorGenerator(sizes=(MODELS[name]["anchors"],), aspect_ratios=((0.5, 1.0, 2.0),))
    roi = MultiScaleRoIAlign(featmap_names=["0"], output_size=7, sampling_ratio=2)
    return FasterRCNN(backbone, num_classes=5, rpn_anchor_generator=anchors, box_roi_pool=roi,
                      min_size=640, max_size=640, image_mean=[0.5] * 3, image_std=[0.25] * 3,
                      box_score_thresh=0.01, box_nms_thresh=0.5, box_detections_per_img=300)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("goruntu")
    ap.add_argument("--model", choices=MODELS, default="B")
    ap.add_argument("--esik", type=float, help="güven eşiği (varsayılan: doğrulamada seçilen)")
    ap.add_argument("--agirlik", help="ağırlık dosyası (varsayılan: weights/<model>_en_iyi.pt)")
    ap.add_argument("--cikti", default="tespit_sonucu.png")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build(args.model)
    path = args.agirlik or f"weights/{args.model}_en_iyi.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()

    img = Image.open(args.goruntu).convert("RGB")
    with torch.no_grad():
        out = model([pil_to_tensor(img).float().to(device) / 255])[0]
    threshold = MODELS[args.model]["esik"] if args.esik is None else args.esik

    draw = ImageDraw.Draw(img)
    count = 0
    for box, label, score in zip(out["boxes"].tolist(), out["labels"].tolist(), out["scores"].tolist()):
        if score < threshold:
            continue
        count += 1
        draw.rectangle(box, outline=COLORS[label - 1], width=2)
        draw.text((box[0], max(box[1] - 11, 0)), f"{CLASSES[label - 1]} {score:.2f}", fill=COLORS[label - 1])
        print(f"{CLASSES[label - 1]}\t{score:.3f}\t{[round(v) for v in box]}")
    img.save(args.cikti)
    print(f"{count} nesne bulundu -> {args.cikti}")


if __name__ == "__main__":
    main()
