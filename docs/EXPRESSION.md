# 表情识别训练与联调

在 Python 3.12 环境中按[数据交接说明](HANDOFF.md)准备 FER，并按[匿名化说明](PILOT.md)生成联调索引与图片。训练步骤只依赖 FER 原图和模型初始权重。

```sh
python -m pip install -r cockpit/expression/requirements.txt
mkdir -p outputs/models/expression
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth -o outputs/models/expression/resnet18-f37072fd.pth
python -m cockpit.expression.train
python -m cockpit.expression.pilot
```

## 训练设置

使用 manifests/fer2013.csv 的 train 24,223 张和 val 2,689 张。两种模型使用交叉熵、AdamW、余弦退火、批量 128、随机种子 42、训练时 50% 水平翻转，各跑 8 轮。权重按验证正确数取最高轮，平局取较早轮。设备自动选择 CUDA、MPS 或 CPU，各平台数值可能略有差异。

- 浅层 CNN 从头训练，三层卷积通道为 32、64、128，各接批归一化、ReLU 和最大池化。输入为 48×48 灰度图，像素除以 255 后减 0.5 再除以 0.25。初始学习率 0.001。
- [ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 从 ImageNet 权重初始化，更换七分类输出层，全网络微调。灰度图双线性缩放至 64×64，通过广播按 ImageNet 三通道均值和标准差归一化。初始学习率 0.0003。

## 交付与复核

outputs/models/expression/ 下的 .pt 包含最佳轮权重、类别顺序和轮次。outputs/metrics/expression/ 下每个模型的 JSON 记录每轮验证准确率，混淆矩阵行是真实类别，列是预测类别，顺序均同表头。pilot.csv 按 sample_id 保存预测，pilot.json 的 correct 表示匹配真实标签的数量，consistent 表示与原图预测一致的数量，二者的分母均为 common。

联调集从验证集每类抽取 20 张。其类别分布和完整验证集不同，且参与过选模。以下结果供开发对比，最终报告应另列冻结方案在保留测试集上的结果。

## 开发结果

在 Apple M4 的 MPS 上训练后重新加载两份权重，复核正确数与训练记录一致。CNN 第 8 轮为 1,508/2,689（56.08%），ResNet-18 第 7 轮为 1,675/2,689（62.29%）。采用后者完成下表评价。

| 方法 | 与原图预测一致 | 真实标签正确 |
|---|---:|---:|
| 原图 | 自身对照 | 85/140（60.71%） |
| 高斯模糊 | 22/140（15.71%） | 25/140（17.86%） |
| SimSwap | 83/140（59.29%） | 67/140（47.86%） |

三种输入全部完成预测。SimSwap 的正确数较原图减少 18 张。结合 Pins 开发结果，当前建议保留 SimSwap 作为主候选，并继续检查替代身份和表情类别对结果的影响。
