"""使用预训练 MobileFaceNet 建立 Pins 闭集身份识别基线。"""
import csv
import json
from collections import defaultdict

import cv2
import numpy as np

from cockpit.datasets import PINS, ROOT

MODELS = ROOT / "outputs/models/identity"
METRICS = ROOT / "outputs/metrics/identity"


class Encoder:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(str(MODELS / "yunet.onnx"), "", (320, 320), 0.7)
        self.net = cv2.dnn.readNetFromONNX(str(MODELS / "w600k_mbf.onnx"))
        self.aligner = cv2.FaceRecognizerSF.create(str(MODELS / "w600k_mbf.onnx"), "")

    def detect(self, image):
        h, w = image.shape[:2]
        scale = 256 / max(w, h)
        small = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.detector.detect(small)
        if faces is None:
            return None
        face = max(faces, key=lambda f: f[2] * f[3]).copy()
        face[:14:2] *= w / small.shape[1]
        face[1:14:2] *= h / small.shape[0]
        return face

    def encode(self, path):
        return self.encode_image(cv2.imread(str(path)))

    def encode_image(self, image):
        if image is None:
            return None, "read_failed"
        face = self.detect(image)
        if face is None:
            return None, "no_face"
        crop = self.aligner.alignCrop(image, face)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5,) * 3, swapRB=True)
        self.net.setInput(blob)
        embedding = self.net.forward().ravel()
        norm = np.linalg.norm(embedding)
        if not np.isfinite(norm) or norm <= 0:
            return None, "invalid_embedding"
        return embedding / norm, "ok"


def main():
    cv2.setNumThreads(1)
    METRICS.mkdir(parents=True, exist_ok=True)
    with (ROOT / "manifests/pins.csv").open() as f:
        rows = list(csv.DictReader(f))
    encoder = Encoder()
    sums = defaultdict(list)
    gallery = [r for r in rows if r["split"] == "gallery"]
    for row in gallery:
        vector, _ = encoder.encode(PINS / row["sample_id"])
        if vector is not None:
            sums[row["label"]].append(vector)
    labels = sorted(sums)
    if set(labels) != {r["label"] for r in gallery}:
        raise ValueError("部分注册身份没有有效模板")
    templates = np.stack([np.mean(sums[k], axis=0) for k in labels])
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)
    np.savez(MODELS / "gallery.npz", labels=labels, templates=templates)
    dev = [r for r in rows if r["split"] == "dev"]
    correct = success = 0
    with (METRICS / "dev.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_id", "method", "prediction", "status"])
        for row in dev:
            vector, status = encoder.encode(PINS / row["sample_id"])
            pred = ""
            if vector is not None:
                pred = labels[np.argmax(np.einsum("ij,j->i", templates, vector))]
                correct += pred == row["label"]
                success += 1
            writer.writerow(["pins", row["sample_id"], "original", pred, status])
    summary = dict(identities=len(labels), gallery=len(gallery), gallery_ok=sum(map(len, sums.values())),
                   dev=len(dev), dev_ok=success, correct=correct, top1_all=correct/len(dev),
                   top1_detected=correct/success if success else None)
    (METRICS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
