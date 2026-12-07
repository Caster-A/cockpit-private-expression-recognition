# 六人小组训练交接

## 首次运行

使用 Python 3.12，在仓库根目录执行以下命令。依赖文件对应预处理环境，各组训练依赖在提交训练代码时补充。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p outputs/models outputs/anonymized outputs/metrics
```

按下表下载并解压相同版本的数据包。每个清单的 sample_id 都相对于本表最后一列，拼接即可打开原图。

| 清单 | 下载来源 | sample_id 的起点 |
|---|---|---|
| manifests/pins.csv | [Pins Face Recognition](https://www.kaggle.com/datasets/hereisburak/pins-face-recognition) | data/pins-face-recognition/105_classes_pins_dataset/ |
| manifests/fer2013.csv | [FER-2013 图片版](https://www.kaggle.com/datasets/msambare/fer2013) | data/fer2013/ |
| manifests/celeba-hq.csv | [CelebA-HQ 1024×1024](https://www.kaggle.com/datasets/lamsimon/celebahq) | data/celeba-hq/celeba_hq/ |

```sh
python -m cockpit.datasets
python -m cockpit.preprocess
git diff --exit-code -- manifests/
```

第一条核对文件数。第二条完整解码图片并重新生成三份清单。第三条将本机结果与本组发布版本比较。已有同版数据时可直接读取仓库中的 CSV；训练时以 split 字段选择样本。FER 清单中的 val 图片实际位于原 train 目录。

## 划分与预处理边界

每个原文件一行。width、height、mode 来自解码后的原图。pixel_sha256 来自图像尺寸和 RGB 像素，用于各数据集内部的完全相同像素检查。标签冲突的相同图片全部标为 exclude_label_conflict；同标签相同图片只保留一份，其余标为 exclude_duplicate。保留副本时优先保留原有 test 或 val 副本。近似重复图片尚未筛查。

Pins 在各身份内按固定哈希顺序划分，约 60% 用于 gallery 注册、20% 为 dev、20% 为 test；同一个人出现在各划分是闭集识别的设计。FER 在原训练集内按表情留出约 10% 作 val，保留原 test。CelebA-HQ 沿用下载版本的 train/val，label 是来源子目录名。pilot=1 标记开发阶段联调子集。所有路径使用正斜杠和 UTF-8。

图像处理留在各模型的加载器：ArcFace 使用所选权重要求的人脸对齐及归一化；FER 灰度图输入 ImageNet 预训练 ResNet 时转三通道，并在训练和推理中使用相同的确定性尺寸与归一化配置。随机增强仅用于训练。SimSwap 将待保护图作为目标、替代身份图作为源；记录替代身份来源及固定选择规则。

## 分工与首轮验收

| 成员 | 负责目录 | 首轮交付 |
|---|---|---|
| A、B | cockpit/identity/ | A 用预训练 ArcFace 在 gallery 建立归一化身份模板；B 用余弦相似度对 dev 做闭集 Top-1，交付预测清单、准确率和检测失败数。 |
| C、D | cockpit/anonymization/ | C 在 CelebA-HQ 验证 SimSwap；D 跑高斯模糊基线。两人用相同的 Pins、FER pilot 图片生成结果，交付匿名图索引及失败样例。 |
| E、F | cockpit/expression/ | E 在 FER train 微调七分类 ResNet-18；F 在相同划分训练浅层 CNN，在 val 比较准确率和混淆矩阵，保存类别顺序与权重。 |
| 全组 | cockpit/evaluation/ | 先用 pilot 跑通配对，再冻结生成方法、识别模型和预处理配置，在 test 运行最终评价。 |

基础实现参考：[InsightFace](https://github.com/deepinsight/insightface)、[SimSwap](https://github.com/neuralchen/SimSwap)、[Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)。SimSwap 为待联调候选，重点记录 48×48 输入的生成成功率。各组在实验记录中写明权重来源、版本、训练命令、随机种子及实际参数。

## 文件交接与计分

匿名化组在 outputs/anonymized/ 下按数据集、方法、sample_id 存图，另交 CSV，列为 dataset,sample_id,method,output_path,status。status 用 ok 或失败原因，失败行保留，output_path 留空。识别组交 CSV，列为 dataset,sample_id,method,prediction,status。原图的 method 统一为 original，模糊为 blur，身份替换为 simswap。prediction 使用清单中的字符串标签。

用 dataset、sample_id 关联原图与匿名图，每种 method 在同一样本上至多一行。Pins 统计正确识别原身份的比例。FER 统计原图与匿名图预测一致的比例，并额外报告相对真实标签的准确率。比较不同方法时同时报告尝试数、共同成功子集大小、各方法失败数，以及共同成功子集上的指标，避免失败样本被混入隐私保护成功数。

仓库包含代码和清单。模型训练、匿名图生成和正式评价由对应小组完成。原始图片按上表下载；生成图、权重和临时结果位于本地 outputs/。

## 本次预处理结果

| 数据集 | 各划分有效图片数 | 相同像素重复排除 | 标签冲突排除 | pilot |
|---|---|---:|---:|---:|
| celeba-hq | train 27974，val 2000 | 26 | 0 | 0 |
| fer2013 | test 7065，train 24223，val 2689 | 1750 | 160 | 140 |
| pins | dev 3463，gallery 10607，test 3463 | 1 | 0 | 105 |

身份组已提供[原图身份识别基线及复现命令](IDENTITY.md)。

匿名化组见[联调脚本与首轮结果](PILOT.md)。

表情组见[训练、选模与联调结果](EXPRESSION.md)。
