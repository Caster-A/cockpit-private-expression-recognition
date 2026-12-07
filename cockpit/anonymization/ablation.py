"""开发集对比：两组替代身份和三档合成图权重。"""
import csv
import json

import cv2
import numpy as np
import torch

from cockpit.anonymization.pilot import OUT, FER, PINS, Encoder, MODELS, load, records, source_vector, swap
from cockpit.expression import train

RESULT = OUT / "metrics/ablation"


def generate_mixed(encoder):
    vector, ids = source_vector(encoder, mixed=True)
    net = load("simswap_256")
    for dataset, base in [("pins", PINS), ("fer2013", FER)]:
        for row in records(dataset):
            if row["pilot"] != "1":
                continue
            key = row["sample_id"]
            image = cv2.imread(str(base / key))
            face = encoder.detect(image)
            output = swap(image, face, net, vector) if face is not None else None
            if output is None:
                raise ValueError(f"生成失败，无法完成全配对比较 {key}")
            if dataset == "fer2013":
                output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
            path = OUT / "anonymized" / dataset / "mixed" / (key + ".png")
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), output):
                raise OSError(path)
        print(dataset, "mixed ready", flush=True)
    (RESULT / "mixed_sources.json").write_text(json.dumps(ids, indent=2))


def evaluate(encoder):
    with np.load(MODELS / "gallery.npz") as gallery:
        labels, templates = gallery["labels"], gallery["templates"]
    checkpoint = torch.load(train.MODELS / "resnet18.pt", map_location="cpu", weights_only=True)
    model = train.network("resnet18")
    model.load_state_dict(checkpoint["weights"])
    model.to(train.DEVICE)
    fer = [r for r in records("fer2013") if r["pilot"] == "1"]
    pins = [r for r in records("pins") if r["pilot"] == "1"]
    original = train.images(FER / r["sample_id"] for r in fer)
    ref = train.predict(model, "resnet18", original).cpu().numpy()
    truth = np.array([checkpoint["labels"].index(r["label"]) for r in fer])
    summary = []
    with (RESULT / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "sample_id", "source", "percent", "prediction", "status"])
        for source in ("simswap", "mixed"):
            for percent in (100, 90, 80):
                weight = percent / 100
                detected = correct = 0
                for row in pins:
                    key = row["sample_id"]
                    path = blended(PINS, "pins", key, source, weight)
                    feature, status = encoder.encode(path)
                    pred = ""
                    if feature is not None:
                        pred = labels[np.argmax(np.einsum("ij,j->i", templates, feature))]
                        detected += 1
                        correct += int(pred == row["label"])
                    writer.writerow(["pins", key, source, percent, pred, status])
                batch = train.images(blended(FER, "fer2013", r["sample_id"], source, weight) for r in fer)
                preds = train.predict(model, "resnet18", batch).cpu().numpy()
                for row, value in zip(fer, preds):
                    writer.writerow(["fer2013", row["sample_id"], source, percent, checkpoint["labels"][value], "ok"])
                summary.append(dict(source=source, percent=percent, pins=len(pins), detected=detected,
                                    identified=correct, fer=len(fer), consistent=int(sum(preds == ref)),
                                    correct=int(sum(preds == truth))))
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def blended(base, dataset, key, source, weight):
    path = OUT / "anonymized" / dataset / source / (key + ".png")
    if weight == 1:
        return path
    mode = cv2.IMREAD_GRAYSCALE if dataset == "fer2013" else cv2.IMREAD_COLOR
    output = cv2.addWeighted(cv2.imread(str(path), mode), weight,
                             cv2.imread(str(base / key), mode), 1 - weight, 0)
    dest = OUT / "anonymized" / dataset / f"{source}_{round(weight * 100)}" / (key + ".png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dest), output):
        raise OSError(dest)
    return dest


if __name__ == "__main__":
    cv2.setNumThreads(1)
    RESULT.mkdir(parents=True, exist_ok=True)
    encoder = Encoder()
    generate_mixed(encoder)
    evaluate(encoder)
