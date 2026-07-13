# QRCode YOLO Training + Crop

本项目支持：
- 训练 YOLO 检测二维码
- 训练前检查图片数量、标注格式和坐标范围
- 对图片进行检测并将二维码区域裁剪保存
- 上传图片查看检测和裁剪效果

> 当前仓库自带的 5 张训练图和 5 张验证图仅用于演示流程，不足以训练可泛化的模型。

## 1. 安装依赖

```bash
pip install -r requirements.txt
```

## 2. 数据集目录（已创建）

```text
datasets/qr/
├─ data.yaml
├─ images/
│  ├─ train/
│  └─ val/
└─ labels/
   ├─ train/
   └─ val/
```

你只需要把图片和标注放到对应目录。

当前项目支持 LabelMe 的 JSON 标注，训练时会自动转换成 YOLO txt 标注。

YOLO 标注格式（自动生成后每行一个框）：

```text
class_id x_center y_center width height
```

说明：
- 坐标是归一化到 [0, 1]
- 当前类别只有 1 类：`qrcode`，所以 class_id 必须是 0
- 如果你当前放的是 LabelMe JSON，也可以直接训练，例如：
  - `images/train/a001.jpg`
  - `labels/train/a001.json`

脚本会自动生成同名 `a001.txt`，再送入 YOLO 训练。

## 3. 常用指令

### 初始化目录（可选）

如果你想重新生成目录结构，可以执行：

```bash
python main.py init
```

### 训练模型

先检查数据：

```bash
python main.py check
```

检查会报告训练/验证图片数、目标数、负样本数，并阻止非法类别或越界坐标进入训练。

默认训练并输出到 `datasets/qr/result/`：

```bash
python main.py train --epochs 80 --imgsz 640 --batch 16 --device 0
```

如果没有 GPU：

```bash
python main.py train --device cpu
```

训练完成后，权重文件通常在：

```text
datasets/qr/result/exp/weights/best.pt
```

重复训练会生成 `exp2`、`exp3` 等目录。测试命令和网页会自动使用修改时间最新的
`best.pt`，也可以通过 `--weights` 明确指定。

### 测试识别

直接运行测试模式即可，它会自动读取 `datasets/qr/test` 并使用训练好的 best.pt：

```bash
python main.py test
```

指定权重或调整阈值：

```bash
python main.py test --weights datasets/qr/result/exp2/weights/best.pt --conf 0.05
```

测试结果默认输出到 `output/`，其中：
- `output/annotated/` 保存带检测框的结果图
- `output/crops/` 保存裁剪出来的二维码区域

如果你想手动指定输入源，也可以继续用旧命令：

```bash
python main.py predict --source datasets/qr/test
```

## 4. 上传测试页面

```bash
streamlit run test_app.py
```

打开网页后上传图片即可查看检测框和裁剪结果。

## 5. 常见问题

1. 提示缺少标注
- 检查 `labels/train`、`labels/val` 是否与图片同名 `.txt` 或 `.json`

2. 训练效果差
- 建议至少准备 200～500 张图片，并包含不同二维码、场景、距离、角度、大小和光照
- 加入一定比例不含二维码的负样本，减少误检
- 按场景划分训练集和验证集，不要把连续视频帧随机分到两边
- 检查标注是否贴合二维码边界
- 数据充分后再增加训练轮数，如 `--epochs 150`；少量图片反复训练只会过拟合

3. 测试出现大量框
- 仓库演示模型使用 `0.05`，避免原先 `0.01` 产生的大量噪声框
- 使用更充分的数据重训后，建议从 `0.25` 开始校准阈值
- 如果真实目标置信度仍很低，应优先扩充数据，而不是长期降低阈值

## 6. 交付前验证

```bash
python -m unittest discover -s tests -v
python main.py check
```
