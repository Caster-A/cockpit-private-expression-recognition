# Pins 原图身份识别基线

从项目根目录运行。输入为 manifests/pins.csv 和交接文档中约定的 Pins 原图目录。

```sh
python -m pip install -r cockpit/identity/requirements.txt
mkdir -p outputs/models/identity
curl -fL https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip -o outputs/models/identity/buffalo_sc.zip
unzip -jo outputs/models/identity/buffalo_sc.zip '*w600k_mbf.onnx' -d outputs/models/identity
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o outputs/models/identity/yunet.onnx
python -m cockpit.identity.baseline
```

识别权重采用 InsightFace buffalo_sc 包内的 MobileFaceNet。YuNet 在长边为 256 像素的图上检测人脸，置信度阈值为 0.7，多脸时取框面积最大的脸。用五点对齐裁切原图到 112×112，转为 RGB 并将像素缩放到 [-1,1]。注册照片的单位特征向量按身份求均值，重新归一化后形成模板。开发图与所有模板作余弦匹配，最高分身份作为预测。

模型文件 SHA-256：

```text
9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f  w600k_mbf.onnx
8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  yunet.onnx
```

输出包括 outputs/models/identity/gallery.npz（身份标签和模板）、outputs/metrics/identity/dev.csv（逐图预测与状态）和同目录的 summary.json。top1_all 的分母是全部开发图，top1_detected 的分母是成功检测并预测的开发图。后续比较匿名图时应复用本次模板并按 sample_id 配对。

权重来源：[InsightFace Model Zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo)、[OpenCV Zoo YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)。InsightFace 提供的预训练权重限非商业研究使用。

## 本次开发集结果

105 个身份全部注册成功。10,607 张注册图中 10,606 张成功提取特征。开发集 3,463 张全部得到预测，3,452 张正确、11 张错误，全样本 Top-1 准确率为 99.68%。此结果只衡量 Pins 已知身份在原始开发图上的闭集识别能力；匿名化效果需后续配对评价。
