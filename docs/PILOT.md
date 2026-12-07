# 匿名化联调

先按 [身份组说明](IDENTITY.md) 建好 gallery.npz。使用 Python 3.12，在项目根目录执行以下命令。

```sh
python -m pip install -r cockpit/anonymization/requirements.txt
mkdir -p outputs/models/swap
for model in 3.0.0/simswap_256 3.4.0/crossface_simswap 3.0.0/arcface_w600k_r50
do
  curl -fL "https://github.com/facefusion/facefusion-assets/releases/download/models-$model.onnx" -o "outputs/models/swap/${model##*/}.onnx"
done
python -m cockpit.anonymization.pilot
```

使用 [FaceFusion 发布的 ONNX 权重](https://github.com/facefusion/facefusion-assets/releases)，输入归一化和五点对齐参考 [FaceFusion 实现](https://github.com/facefusion/facefusion)。[SimSwap 原项目](https://github.com/neuralchen/SimSwap)提供方法说明。

按清单顺序取 CelebA-HQ 训练集中前 8 张可检测图，将 R50 特征平均后用 CrossFace 转换并归一化，作为统一的替代身份。固定来源便于复现，但只测试了一个替代向量。目标图取最大人脸，五点对齐到 256×256，生成后用柔边椭圆融合回原尺寸。模糊对整图使用标准差为短边 6% 的高斯核。FER 输出转回灰度。匿名图为 PNG，保留原始文件名并追加 .png。

outputs/metrics/pilot/index.csv 记录两种处理的路径和状态。按 dataset 和 sample_id 关联原图，输出路径相对于项目根目录。identity.csv 保存 Pins 三种输入的逐图预测。summary.json 的 common 记录三种输入均成功识别的样本数和各方法正确数。生成成功仅表示输出完成。表情组还需使用冻结的分类器在 FER 上评价一致率及真实标签准确率。

## 首轮结果

Pins 105 张开发图中，原图识别正确 104 张，SimSwap 后正确 17 张，二者均检测成功 105 张。模糊后仅检测到 43 张。限定三种输入均能检测的 43 张，原图、模糊和 SimSwap 分别正确 43、5、7 张。另有 62 张模糊图检测失败，单独统计。FER 的 140 张验证图两种方法均完成输出。全部 490 张处理图已核对尺寸和可读性。此次替代向量的 8 张来源图均来自 female 子目录，尚未比较不同来源的影响。

## 替代身份和融合比例实验

完成[表情训练](EXPRESSION.md)及前述联调后运行 `python -m cockpit.anonymization.ablation`。使用同一套身份模板和第 7 轮 ResNet-18。原来源取 CelebA-HQ 训练清单 female 目录前 8 张可检测图，混合来源从 female 和 male 各取前 4 张可检测图。百分比是最终 SimSwap 图在线性混合中的像素权重，余量取原图。100% 直接使用 SimSwap 输出。

| 来源 | 合成图占比 | 认出原身份 / 105 ↓ | 表情一致 / 140 ↑ | 表情正确 / 140 ↑ |
|---|---:|---:|---:|---:|
| 原来源 | 100% | 17 | 83 | 67 |
| 原来源 | 90% | 25 | 95 | 75 |
| 原来源 | 80% | 53 | 100 | 78 |
| 混合来源 | 100% | 38 | 94 | 71 |
| 混合来源 | 90% | 56 | 97 | 74 |
| 混合来源 | 80% | 74 | 97 | 78 |

所有组均成功检测全部 105 张 Pins 图片。原来源从 100% 降至 90% 时，表情一致多 12 张，真实标签正确多 8 张，原身份被认出多 8 张。继续降到 80% 只再多 5 张一致，却额外认出 28 个原身份。建议保留原来源 100% 作隐私优先方案，90% 作折中候选。两组均只测试一个固定向量，无法归因于来源性别。联调集参与选型，最终指标应在方案冻结后独立测试。

逐图预测、混合来源清单和汇总位于 outputs/metrics/ablation/，生成图位于 outputs/anonymized/。
