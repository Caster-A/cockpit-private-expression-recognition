"""课程数据集的默认位置和清点入口。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PINS = DATA / "pins-face-recognition" / "105_classes_pins_dataset"
CELEBA = DATA / "celeba-hq" / "celeba_hq"
FER = DATA / "fer2013"

# 数量对应当前下载版本，用于发现目录错误或缺失文件。
SPLITS = (
    (PINS, 17534),
    (CELEBA / "train", 28000),
    (CELEBA / "val", 2000),
    (FER / "train", 28709),
    (FER / "test", 7178),
)


def main():
    valid = True
    for folder, expected in SPLITS:
        if not folder.is_dir():
            print(f"缺少目录 {folder}")
            valid = False
            continue
        count = sum(
            1 for path in folder.rglob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.is_file()
        )
        print(f"{folder.relative_to(ROOT)}  {count} / {expected}")
        valid = valid and count == expected
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
