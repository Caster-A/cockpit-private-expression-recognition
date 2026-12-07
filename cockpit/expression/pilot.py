"""按验证集正确数选择模型，在三种输入的共同成功样本上计算一致率。"""
import csv
import json

import torch

from cockpit.expression.train import DEVICE, FER, LABELS, MODELS, OUT, ROOT, images, network, predict, rows


def main():
    scores = {}
    for name in ("cnn", "resnet18"):
        report = json.loads((OUT / f"{name}.json").read_text())
        scores[name] = report["best_correct"]
    name = max(scores, key=scores.get)
    checkpoint = torch.load(MODELS / f"{name}.pt", map_location="cpu", weights_only=True)
    if checkpoint["labels"] != LABELS:
        raise ValueError("模型标签顺序不一致")
    model = network(name)
    model.load_state_dict(checkpoint["weights"])
    model.to(DEVICE)
    truth = {r["sample_id"]: r["label"] for r in rows("val") if r["pilot"] == "1"}
    paths = {"original": {key: FER / key for key in truth}, "blur": {}, "simswap": {}}
    with (ROOT / "outputs/metrics/pilot/index.csv").open() as file:
        for row in csv.DictReader(file):
            if row["dataset"] == "fer2013" and row["status"] == "ok":
                paths[row["method"]][row["sample_id"]] = ROOT / row["output_path"]
    common = sorted(set.intersection(*(set(v) for v in paths.values())))
    summary = dict(model=name, epoch=checkpoint["epoch"], attempted=len(truth), common=len(common))
    predictions = {}
    with (OUT / "pilot.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "sample_id", "method", "prediction", "status"])
        for method, files in paths.items():
            keys = [key for key in truth if key in files]
            values = predict(model, name, images(files[k] for k in keys)).tolist()
            result = {k: LABELS[i] for k, i in zip(keys, values)}
            predictions[method] = result
            for key in truth:
                writer.writerow(["fer2013", key, method, result.get(key, ""), "ok" if key in result else "missing"])
            summary[method] = dict(correct=sum(result[k] == truth[k] for k in common),
                                   consistent=sum(result[k] == predictions["original"][k] for k in common),
                                   missing=len(truth)-len(keys))
    (OUT / "pilot.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
