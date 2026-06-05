from __future__ import annotations

from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from utils.config import ensure_dir, resolve_project_path
from utils.device import require_cuda
from utils.inference import load_model_from_checkpoint, predict_batch
from utils.transforms import preprocess_image
from utils.visualization import image_to_rgb_array, save_detection_images


st.set_page_config(page_title="工业图像异常检测", layout="wide")

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .subtle {
        color: #667085;
        margin-bottom: 1rem;
    }
    .metric-card {
        border: 1px solid #eaecf0;
        border-radius: 8px;
        padding: 1rem;
        background: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def cached_load_model(model_name: str, checkpoint_path: str):
    device = require_cuda()
    model, metadata = load_model_from_checkpoint(model_name, checkpoint_path, device=device)
    return model, metadata, device


def default_checkpoint(model_name: str, category: str) -> str:
    if model_name == "efficientad":
        return f"checkpoints/efficientad/{category}/best.pth"
    return f"checkpoints/autoencoder/{category}/best.pth"


def main() -> None:
    st.markdown('<div class="main-title">工业图像异常检测与定位系统</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtle">EfficientAD 主模型 / AutoEncoder baseline / GPU 推理 / 热力图可视化</div>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("模型设置")
        model_name = st.selectbox("模型", ["efficientad", "autoencoder"], format_func=lambda x: "EfficientAD" if x == "efficientad" else "AutoEncoder")
        category = st.text_input("类别", value="bottle")
        checkpoint = st.text_input("Checkpoint", value=default_checkpoint(model_name, category))
        image_size = st.number_input("输入尺寸", min_value=128, max_value=512, value=256, step=32)
        save_dir = st.text_input("保存目录", value="results/ui_outputs")

    uploaded = st.file_uploader("上传一张工业产品图片", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])

    if uploaded is None:
        st.info("请先上传图片。")
        return

    image = Image.open(uploaded).convert("RGB")
    detect = st.button("开始检测", type="primary", use_container_width=True)

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="原始图像", use_container_width=True)

    if not detect:
        return

    try:
        checkpoint_path = resolve_project_path(checkpoint)
        model, metadata, device = cached_load_model(model_name, str(checkpoint_path))
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    tensor = preprocess_image(
        image,
        image_size=int(image_size),
        normalize=model_name != "efficientad",
    ).unsqueeze(0).to(device)
    with torch.no_grad():
        anomaly_maps, scores = predict_batch(model_name, model, tensor)

    anomaly_map = anomaly_maps[0, 0].detach().cpu().numpy()
    score = float(scores[0].detach().cpu())
    threshold = float(metadata.get("threshold", 0.5))
    result = "异常" if score > threshold else "正常"

    output_dir = ensure_dir(resolve_project_path(save_dir))
    image_rgb = image_to_rgb_array(image)
    paths = save_detection_images(output_dir, uploaded.name, image_rgb, anomaly_map)

    with right:
        st.image(str(paths["overlay"]), caption="热力图叠加结果", use_container_width=True)

    heatmap_col, info_col = st.columns([1, 1])
    with heatmap_col:
        st.image(str(paths["heatmap"]), caption="异常热力图", use_container_width=True)

    with info_col:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("异常分数", f"{score:.6f}")
        st.metric("阈值", f"{threshold:.6f}")
        st.metric("判断结果", result)
        st.write(f"结果已保存到：`{output_dir}`")
        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
