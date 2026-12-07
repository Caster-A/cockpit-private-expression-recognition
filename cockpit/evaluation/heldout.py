"""冻结模型后的测试评价。失败项单列，所有配对比较均使用相同样本。"""
import csv
import json
from collections import Counter

import cv2
import numpy as np
import torch

from cockpit.evaluation.generate import DEST, RESULT, ROOTS
from cockpit.anonymization.pilot import records, Encoder, MODELS
from cockpit.expression import train

METHODS = ("original", "simswap", "simswap_90")


def inputs(dataset, key, status):
    mode = cv2.IMREAD_GRAYSCALE if dataset == "fer2013" else cv2.IMREAD_COLOR
    image = cv2.imread(str(ROOTS[dataset] / key), mode)
    if image is None:
        raise FileNotFoundError(key)
    if status != "ok":
        return [image, None, None]
    generated = cv2.imread(str(DEST / dataset / (key + ".png")), mode)
    if generated is None or generated.shape != image.shape:
        raise ValueError(key)
    return [image, generated, cv2.addWeighted(generated, .9, image, .1, 0)]


def identity(samples, statuses):
    encoder = Encoder()
    with np.load(MODELS / "gallery.npz") as gallery:
        labels, templates = gallery["labels"], gallery["templates"]
    for key in samples:
        result = {}
        for method, image in zip(METHODS, inputs("pins", key, statuses[key])):
            if image is None:
                result[method] = ("", "generation_" + statuses[key])
                continue
            vector, status = encoder.encode_image(image)
            pred = "" if vector is None else labels[np.argmax(np.einsum("ij,j->i", templates, vector))]
            result[method] = (pred, status)
        yield key, result


def expression(samples, statuses):
    checkpoint = torch.load(train.MODELS / "resnet18.pt", map_location="cpu", weights_only=True)
    model = train.network("resnet18")
    model.load_state_dict(checkpoint["weights"])
    model.to(train.DEVICE)
    keys = list(samples)
    for offset in range(0, len(keys), 128):
        batch = keys[offset:offset+128]
        frames = [inputs("fer2013", k, statuses[k]) for k in batch]
        valid = [image for triple in frames for image in triple if image is not None]
        tensor = torch.from_numpy(np.stack(valid)).to(train.DEVICE).float().unsqueeze(1) / 255
        pred = iter(train.predict(model, "resnet18", tensor).tolist())
        for key, triple in zip(batch, frames):
            result = {}
            for method, image in zip(METHODS, triple):
                if image is None:
                    result[method] = ("", "generation_" + statuses[key])
                else:
                    result[method] = (checkpoint["labels"][next(pred)], "ok")
            yield key, result


def evaluate(dataset, predictor):
    truth = {r["sample_id"]: r["label"] for r in records(dataset) if r["split"] == "test"}
    with (RESULT / "generation.csv").open() as file:
        statuses = {r["sample_id"]: r["status"] for r in csv.DictReader(file) if r["dataset"] == dataset}
    if statuses.keys() != truth.keys():
        raise ValueError(f"{dataset} 生成清单不完整")
    predictions = {method: {} for method in METHODS}
    failures = {method: Counter() for method in METHODS}
    with (RESULT / f"{dataset}.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "sample_id", "method", "prediction", "status"])
        for key, result in predictor(truth, statuses):
            for method, (label, status) in result.items():
                writer.writerow([dataset, key, method, label, status])
                if status == "ok":
                    predictions[method][key] = label
                else:
                    failures[method][status] += 1
    common = set.intersection(*(set(v) for v in predictions.values()))
    summary = dict(attempted=len(truth), generation=Counter(statuses.values()), common=len(common))
    for method, values in predictions.items():
        summary[method] = dict(failures=failures[method], valid=len(values),
                               correct=sum(label == truth[k] for k, label in values.items()),
                               paired_correct=sum(values[k] == truth[k] for k in common))
        if dataset == "fer2013":
            summary[method]["consistent"] = sum(values[k] == predictions["original"][k] for k in common)
    (RESULT / f"{dataset}.json").write_text(json.dumps(summary, indent=2))
    print(dataset, summary, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    evaluate("pins", identity)
    evaluate("fer2013", expression)
