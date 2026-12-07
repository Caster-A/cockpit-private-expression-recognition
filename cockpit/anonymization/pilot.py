"""对固定开发样本生成匿名图，复用注册模板评价身份保留情况。"""
import csv
import json

import cv2
import numpy as np
import onnxruntime as ort

from cockpit.datasets import ROOT, PINS, FER, CELEBA
from cockpit.identity.baseline import Encoder, MODELS

OUT = ROOT / "outputs"
RESULT = OUT / "metrics/pilot"
POINTS = np.float32([[.35473214, .45658929], [.64526786, .45658929],
                     [.5, .61154464], [.37913393, .776875], [.62086607, .776875]]) * 256


def records(dataset):
    with (ROOT / "manifests" / f"{dataset}.csv").open(encoding="utf8") as f:
        yield from csv.DictReader(f)


def load(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(OUT / "models/swap" / (name + ".onnx")),
                                options, providers=["CPUExecutionProvider"])


def forward(net, array):
    return net.run(None, {net.get_inputs()[0].name: array})[0]


def source_vector(encoder, mixed=False):
    recognizer = load("arcface_w600k_r50")
    converter = load("crossface_simswap")
    embeddings = []
    ids = []
    for row in records("celeba-hq"):
        if row["split"] != "train":
            continue
        if mixed and row["label"] != ("female" if len(ids) < 4 else "male"):
            continue
        image = cv2.imread(str(CELEBA / row["sample_id"]))
        face = encoder.detect(image)
        if face is None:
            continue
        crop = encoder.aligner.alignCrop(image, face)
        blob = cv2.dnn.blobFromImage(crop, 1/127.5, (112, 112), (127.5,)*3, swapRB=True)
        embeddings.append(forward(recognizer, blob))
        ids.append(row["sample_id"])
        if len(ids) == 8:
            break
    if len(ids) != 8:
        raise ValueError("替代身份样本不足")
    vector = forward(converter, np.mean(embeddings, axis=0)).reshape(1, 512)
    return vector / np.linalg.norm(vector), ids


def swap(image, face, net, vector):
    transform, _ = cv2.estimateAffinePartial2D(face[4:14].reshape(5, 2), POINTS, method=cv2.LMEDS)
    if transform is None:
        return None
    crop = cv2.warpAffine(image, transform, (256, 256), borderMode=cv2.BORDER_REPLICATE)
    rgb = crop[:, :, ::-1].astype(np.float32) / 255
    rgb -= [.485, .456, .406]
    rgb /= [.229, .224, .225]
    inputs = {"source": vector, "target": rgb.transpose(2, 0, 1)[None]}
    generated = net.run(None, inputs)[0][0].transpose(1, 2, 0)
    if not np.isfinite(generated).all():
        return None
    bgr = generated[:, :, ::-1].clip(0, 1) * 255
    mask = np.zeros((256, 256), np.float32)
    cv2.ellipse(mask, (128, 140), (105, 112), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), 9)
    inverse = cv2.invertAffineTransform(transform)
    size = image.shape[1::-1]
    alpha = cv2.warpAffine(mask, inverse, size)[:, :, None]
    patch = cv2.warpAffine(bgr, inverse, size)
    return np.rint(alpha * patch + (1 - alpha) * image).clip(0, 255).astype(np.uint8)


def main():
    cv2.setNumThreads(1)
    RESULT.mkdir(exist_ok=True, parents=True)
    encoder = Encoder()
    vector, ids = source_vector(encoder)
    net = load("simswap_256")
    with np.load(MODELS / "gallery.npz") as gallery:
        labels, templates = gallery["labels"], gallery["templates"]
    summary = {"source_ids": ids}
    with (RESULT / "index.csv").open("w", newline="") as idx, (RESULT / "identity.csv").open("w", newline="") as pred:
        index = csv.writer(idx)
        predictions = csv.writer(pred)
        index.writerow(["dataset", "sample_id", "method", "output_path", "status"])
        predictions.writerow(["dataset", "sample_id", "method", "prediction", "status"])
        for dataset, base in [("pins", PINS), ("fer2013", FER)]:
            samples = [r for r in records(dataset) if r["pilot"] == "1"]
            truth = {r["sample_id"]: r["label"] for r in samples}
            results = {}
            for method in ["original", "blur", "simswap"]:
                valid = {}
                generated = 0
                for key in truth:
                    path = base / key
                    status = "ok"
                    if method != "original":
                        image = cv2.imread(str(path))
                        if method == "blur":
                            output = cv2.GaussianBlur(image, (0, 0), min(image.shape[:2]) * .06)
                        else:
                            face = encoder.detect(image)
                            output = swap(image, face, net, vector) if face is not None else None
                            if output is None:
                                status = "no_face" if face is None else "swap_failed"
                        path = OUT / "anonymized" / dataset / method / (key + ".png")
                        if output is not None:
                            path.parent.mkdir(parents=True, exist_ok=True)
                            if dataset == "fer2013":
                                output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
                            if not cv2.imwrite(str(path), output):
                                raise OSError(path)
                        index.writerow([dataset, key, method, path.relative_to(ROOT).as_posix() if status == "ok" else "", status])
                    generated += status == "ok"
                    if dataset == "pins":
                        if status == "ok":
                            feature, status = encoder.encode(path)
                            if feature is not None:
                                valid[key] = labels[np.argmax(np.einsum("ij,j->i", templates, feature))]
                        predictions.writerow([dataset, key, method, valid.get(key, ""), status])
                results[method] = valid
                summary[dataset + "_" + method] = dict(total=len(truth), generated=generated)
                if dataset == "pins":
                    summary[dataset + "_" + method].update(detected=len(valid), correct=sum(v == truth[k] for k, v in valid.items()))
            if dataset == "pins":
                common = set.intersection(*(set(v) for v in results.values()))
                summary["common"] = {"n": len(common), **{m: sum(v[k] == truth[k] for k in common) for m, v in results.items()}}
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
