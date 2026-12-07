"""在同一份 FER 开发划分上训练、选择表情模型。"""
import csv
import json

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from cockpit.datasets import ROOT, FER

MODELS = ROOT / "outputs/models/expression"
OUT = ROOT / "outputs/metrics/expression"
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
LABELS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
BATCH = 128
EPOCHS = 8


def rows(split):
    with (ROOT / "manifests/fer2013.csv").open() as file:
        return [r for r in csv.DictReader(file) if r["split"] == split]


def images(paths):
    pixels = np.stack([cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths])
    return torch.from_numpy(pixels).to(DEVICE).float().unsqueeze(1) / 255


def data(split):
    samples = rows(split)
    x = images(FER / r["sample_id"] for r in samples)
    y = torch.tensor([LABELS.index(r["label"]) for r in samples], device=DEVICE)
    return x, y


def network(name, pretrained=False):
    if name == "cnn":
        layers = []
        channels = 1
        for width in (32, 64, 128):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1, bias=False),
                           nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width
        return nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.4), nn.Linear(128 * 6 * 6, 7))
    model = resnet18()
    if pretrained:
        model.load_state_dict(torch.load(MODELS / "resnet18-f37072fd.pth", map_location="cpu", weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, 7)
    return model


def prepare(x, name):
    if name == "cnn":
        return (x - .5) / .25
    x = F.interpolate(x, (64, 64), mode="bilinear", align_corners=False)
    mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return (x - mean) / std


@torch.no_grad()
def predict(model, name, x):
    model.eval()
    return torch.cat([model(prepare(batch, name)).argmax(1) for batch in x.split(BATCH)])


def train(name, training, validation):
    torch.manual_seed(42)
    x, y = training
    vx, vy = validation
    model = network(name, pretrained=True).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001 if name == "cnn" else .0003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    best = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for ids in torch.randperm(len(y), device=DEVICE).split(BATCH):
            batch = x[ids]
            flip = torch.rand((len(ids), 1, 1, 1), device=DEVICE) < .5
            batch = torch.where(flip, batch.flip(3), batch)
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(prepare(batch, name)), y[ids])
            loss.backward()
            optimizer.step()
        scheduler.step()
        pred = predict(model, name, vx)
        correct = (pred == vy).sum().item()
        history.append(correct / len(vy))
        print(name, epoch, correct, len(vy), history[-1], flush=True)
        if correct > best:
            best = correct
            torch.save({"weights": model.state_dict(), "labels": LABELS, "epoch": epoch}, MODELS / f"{name}.pt")
            matrix = np.zeros((7, 7), dtype=int)
            np.add.at(matrix, (vy.cpu().numpy(), pred.cpu().numpy()), 1)
            np.savetxt(OUT / f"{name}_confusion.csv", matrix, fmt="%d", delimiter=",", header=",".join(LABELS), comments="")
        (OUT / f"{name}.json").write_text(json.dumps(dict(labels=LABELS, val_accuracy=history, best_correct=best, total=len(vy)), indent=2))
    return best


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    print(DEVICE, flush=True)
    training = data("train")
    validation = data("val")
    scores = {name: train(name, training, validation) for name in ("cnn", "resnet18")}
    print(scores)
