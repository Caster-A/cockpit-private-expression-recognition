"""按固定来源生成测试集 SimSwap 图，支持断点续跑。"""
import csv
import torch
from cockpit.evaluation.accelerated import TorchSwap

import cv2

from cockpit.anonymization.pilot import OUT, PINS, FER, Encoder, load, records, source_vector, swap

DEST = OUT / "anonymized/test"
RESULT = OUT / "metrics/test"
ROOTS = {"pins": PINS, "fer2013": FER}


def generate(item, encoder, net, vector):
    dataset, key = item
    path = DEST / dataset / (key + ".png")
    if path.exists():
        return dataset, key, "ok"
    image = cv2.imread(str(ROOTS[dataset] / key))
    face = encoder.detect(image)
    if face is None:
        return dataset, key, "no_face"
    output = swap(image, face, net, vector)
    if output is None:
        return dataset, key, "swap_failed"
    if dataset == "fer2013":
        output = cv2.cvtColor(output, cv2.COLOR_BGR2GRAY)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.png")
    if not cv2.imwrite(str(temp), output):
        raise OSError(path)
    temp.replace(path)
    return dataset, key, "ok"


def main():
    RESULT.mkdir(parents=True, exist_ok=True)
    vector, ids = source_vector(Encoder())
    (RESULT / "sources.txt").write_text("\n".join(ids))
    tasks = [(ds, row["sample_id"]) for ds in ROOTS for row in records(ds) if row["split"] == "test"]
    cv2.setNumThreads(1)
    encoder = Encoder()
    if torch.backends.mps.is_available():
        net = TorchSwap(OUT / "models/swap/simswap_256.onnx", "mps")
    else:
        net = load("simswap_256")
    with (RESULT / "generation.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "sample_id", "status"])
        for i, item in enumerate(tasks, 1):
            writer.writerow(generate(item, encoder, net, vector))
            if i % 500 == 0:
                file.flush()
                print(i, len(tasks), flush=True)


if __name__ == "__main__":
    main()
