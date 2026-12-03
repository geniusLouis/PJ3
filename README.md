# PJ3 深度图像分类

复旦大学智能信息处理课程项目，组 2-2。使用 Python、PyTorch 和 torchvision，对 Food-101 六类子集及 Imagenette 320px 进行端到端分类，并与 PJ2 的 HSV 全局特征、SIFT 视觉词袋局部特征对照。

提交截止为 2026 年 12 月 23 日 23:59。由一位组员提交 `Project3-2-2.docx`。课程安排于 12 月 24 日分组汇报，本组汇报轮次按课程安排执行。

## 数据与启动

| 数据集 | 类别 | 训练 | 验证 | 测试 |
| --- | ---: | ---: | ---: | ---: |
| Food-101 课程子集 | 6 | 3828 | 672 | 1500 |
| Imagenette 320px | 10 | 8049 | 1420 | 3925 |

在 PJ2 官方训练池内按类别、种子 42 抽取约 15% 作验证。原测试集样本全部保留，Imagenette 课程包的 `val/` 仍对应最终测试，PJ3 的 `val` 是另从原 `train/` 取出的验证子集。固定清单在 `data/splits/`，路径相对 `data/raw/`。标签 ID 从 `data/*_labels.csv` 读取；后续实验按清单执行。

从 Elearning 下载同 PJ2 的 `PJ2--food_101_dataset.tgz` 和 `PJ2--imagenette2-320.tgz`。公开仓库提供校验值、清单和准备脚本。原图从课程渠道获取。来源见 [ETH Zurich Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) 与 [fastai Imagenette](https://github.com/fastai/imagenette)。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/setup_data.py "/存放两份课程压缩包的目录"
python code/prepare_splits.py
```

数据已解包时直接运行第二个脚本即可。队内在实验记录里注明 Python、Torch、Torchvision、设备和随机种子。GPU、Apple MPS、CPU 按实际设备选用。

## 实验协议

- 主对照为随机初始化 ResNet-18、端到端训练，两套数据各自训练分类头和骨干。同一验证划分按 Macro-F1 选 checkpoint，测试只评估选定模型。训练可用随机裁剪和水平翻转，验证和测试使用确定性变换。
- 迁移对照使用 [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) 的固定 ImageNet 权重，冻结骨干并训练线性分类头。Imagenette 源自 ImageNet，迁移结果单列，说明预训练类别重叠和样本级重合未经排查。两种深度方案同时改变初始化和可训练参数范围，不能将差值只归因于某一因素。
- 测试输出统一为 `sample_id,y_true,y_pred`。准确率、Macro-F1、逐类 F1、混淆矩阵都基于官方测试清单。PJ2 快照位于 `results/pj2/`，来自第 3、5、6 章。对比时注明 PJ2 与 PJ3 的训练预算和预训练差异。Food-101 在 PJ2 发现一对跨划分像素相同的样本，主结果保留原划分并在局限中说明。

## 分工与交接

| 建议交付 | 成员 | 接收 | 实现与交付 | 报告 |
| --- | --- | --- | --- | --- |
| 12 月 6 日 | 卢远卓 | 固定清单、两份课程包 | `dataset.py`。实现 PyTorch Dataset 和 DataLoader，核对划分与标签、变换输出和批次形状，提交数据核对表及样本预览 | 1 数据与加载 |
| 12 月 9 日 | 于智博 | 数据加载接口及变换设置 | `models.py`。接入随机及预训练 ResNet-18、替换分类头，验证输出维数与冻结状态，记录参数量并跑小批前向与反向 | 2 网络与特征 |
| 12 月 12 日 | 竺钱成 | 数据加载与模型工厂 | `train_end_to_end.py`。在两套数据训练随机初始化模型，按验证 Macro-F1 保存最佳 checkpoint，记录曲线与选参依据 | 3 端到端训练 |
| 12 月 15 日 | 张帅宇 | 数据、模型工厂与第 3 章训练设置 | `train_transfer.py`。实现冻结骨干和线性头训练，核查骨干参数与 BatchNorm 状态，提交两套数据的曲线和 checkpoint 配置 | 4 迁移学习 |
| 12 月 18 日 | 杨晓芳 | 两种模型的验证最优 checkpoint | `evaluate.py`。统一评估四组深度实验，提交逐图预测、总体与逐类指标、混淆矩阵，核对官方测试覆盖 | 5 测试评估 |
| 12 月 21 日 | 郑周锐 | 第 5 章预测与 PJ2 基线 | `compare_results.py`。汇总四条方法在两套数据的表现，比较逐类结果和典型错例，说明预训练与训练预算差异 | 6 方法比较 |

每位成员提交自己的脚本、可复现命令和对应章节。大体积 checkpoint 放本地或通过组内渠道交接，同时在 Git 记录配置与文件名。按顺序从最新主分支接力，一次由一人编辑 `report/Project3-2-2.docx`。12 月 22 日做全组复核，报告中的已有函数须说明工作原理。

## 第 1 章数据接口

完成解包后，在仓库根目录运行：

```bash
python code/audit_data.py
# 另存两套课程图的样本预览到本地 runs/ 目录
python code/audit_data.py --preview-dir runs/chapter1-preview
```

审计重新解码全部清单图像、校验 PJ2 原测试集及其顺序，检查训练和验证的并集、逐类数量、解码尺寸、跨集合完全一致像素及首批张量。结果位于 `results/data_audit/`。像素审计按应用 EXIF 方向后的 RGB 和宽高计算 SHA-256，能复核完全相同的解码结果。主实验保留课程指定测试划分。

后续训练脚本放在 `code/`，可直接导入以下接口：

```python
import torch
from dataset import build_dataloaders

torch.manual_seed(42)
loaders, class_names = build_dataloaders(
    "food101", batch_size=32, num_workers=0, seed=42, splits=("train", "val"),
)
images, targets, sample_ids = next(iter(loaders["train"]))
num_classes = len(class_names)
```

- 数据集参数为 `food101` 或 `imagenette`。按标签清单的 `label_id` 解释 `class_names`，混淆矩阵和预测导出沿用这一映射。评估入口可传 `splits=("test",)`，验证和测试按清单顺序返回样本。
- `images` 的形状为 `(B, 3, 224, 224)`，默认 float32；`targets` 为形状 `(B,)` 的 int64 类别索引；`sample_ids` 与批次一一对应，用于复核测试覆盖和对齐 PJ2 结果。
- 训练采用随机面积裁剪与水平翻转；验证和测试采用短边缩放至 256 再中心裁剪 224。三个集合均按固定的 ImageNet RGB 均值和标准差归一化。同一预处理用于两种深度路线。
- 加载器用各自的 `torch.Generator` 初始化采样及 worker；`num_workers=0` 时训练变换使用主进程的 PyTorch 随机数，请在程序入口调用 `torch.manual_seed(seed)`。重现实验需同时记录种子、设备与 worker 数。默认 `drop_last=False`，验证与测试包含尾批。
- 如在 CUDA 环境加载输入，可按设备设置 `pin_memory=True`。macOS 下启用多 worker 时，请把训练程序入口放进 `if __name__ == "__main__":`。
