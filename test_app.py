from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from main import DEFAULT_CONFIDENCE, DEFAULT_TRAIN_PROJECT, find_latest_best_weight


PROJECT_ROOT = Path(__file__).resolve().parent


def default_weights() -> str:
    try:
        return str(find_latest_best_weight(DEFAULT_TRAIN_PROJECT))
    except FileNotFoundError:
        return ""


@st.cache_resource(show_spinner="正在加载模型...")
def load_model(weights_path: str, modified_ns: int) -> YOLO:
    del modified_ns  # 权重更新后让 Streamlit 自动刷新缓存。
    return YOLO(weights_path)


st.set_page_config(page_title="二维码检测测试", page_icon="QR", layout="wide")
st.title("二维码检测与裁剪测试")
st.caption("上传图片后，自动检测二维码并展示框选结果与裁剪区域。")

with st.sidebar:
    st.header("模型参数")
    weights = st.text_input("权重路径", value=default_weights())
    conf = st.slider("置信度阈值", 0.01, 0.95, DEFAULT_CONFIDENCE, 0.01)
    st.caption("演示模型建议 0.05；使用更充分的数据重训后建议从 0.25 开始调节。")
    iou = st.slider("IoU 阈值", 0.05, 0.95, 0.45, 0.01)

uploaded_file = st.file_uploader("上传一张图片", type=["jpg", "jpeg", "png", "bmp", "webp"])

if uploaded_file is None:
    st.info("请先上传图片进行测试。")
    st.stop()

image_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

if image_bgr is None:
    st.error("图片读取失败，请换一张图片再试。")
    st.stop()

weights_path = Path(weights)
if not weights_path.exists():
    st.error("未找到权重文件。请先训练模型，或在侧栏填写有效的 best.pt 路径。")
    st.stop()

model = load_model(str(weights_path), weights_path.stat().st_mtime_ns)
result = model.predict(source=image_bgr, conf=conf, iou=iou, verbose=False)[0]

annotated_bgr = result.plot()
annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

left_col, right_col = st.columns(2)
with left_col:
    st.subheader("原图")
    st.image(original_rgb, use_container_width=True)
with right_col:
    st.subheader("检测结果")
    st.image(annotated_rgb, use_container_width=True)

boxes = result.boxes
if boxes is None or len(boxes) == 0:
    st.warning(f"在置信度阈值 {conf:.2f} 下没有检测到二维码。")
    st.stop()

scores = boxes.conf.cpu().numpy() if boxes.conf is not None else []
st.success(f"检测到 {len(boxes)} 个二维码")
if len(scores):
    st.caption("置信度：" + "、".join(f"{score:.2f}" for score in scores))

st.subheader("裁剪结果")
crop_cols = st.columns(min(3, len(boxes)))
for idx, box in enumerate(boxes.xyxy.cpu().numpy(), start=1):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image_bgr.shape[1], x2)
    y2 = min(image_bgr.shape[0], y2)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        continue

    target_col = crop_cols[(idx - 1) % len(crop_cols)]
    with target_col:
        st.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=f"二维码 {idx}", use_container_width=True)
