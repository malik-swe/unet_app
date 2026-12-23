"""U-Net segmentation demo: pedestrians and liver ultrasound."""
import json
from pathlib import Path

import numpy as np
import streamlit as st
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

ROOT = Path(__file__).parent
SIZE = 128
TASKS = json.loads((ROOT / "results" / "tasks.json").read_text())

st.set_page_config(page_title="U-Net segmentation", layout="wide")


@st.cache_resource
def load_model(key):
    interpreter = Interpreter(model_path=str(ROOT / "models" / f"{key}.tflite"))
    interpreter.allocate_tensors()
    return interpreter


def predict(key, image):
    """Return the 128 x 128 foreground probability map for a PIL image."""
    x = np.asarray(image.resize((SIZE, SIZE), Image.BILINEAR), np.float32) / 255.0
    net = load_model(key)
    net.set_tensor(net.get_input_details()[0]["index"], x[None])
    net.invoke()
    return net.get_tensor(net.get_output_details()[0]["index"])[0, :, :, 0].copy()


def dice_iou(true, pred, eps=1e-7):
    inter = np.logical_and(true, pred).sum()
    union = np.logical_or(true, pred).sum()
    return (2 * inter + eps) / (true.sum() + pred.sum() + eps), (inter + eps) / (union + eps)


def to_display(mask, size):
    return Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)


def overlay(image, mask):
    base = np.asarray(image, np.float32)
    m = np.asarray(to_display(mask, image.size)) > 0
    base[m] = 0.55 * base[m] + 0.45 * np.array([255, 60, 60], np.float32)
    return Image.fromarray(base.astype(np.uint8))


st.title("U-Net semantic segmentation")
key = st.radio("Model", list(TASKS), format_func=lambda k: TASKS[k]["title"], horizontal=True)
task = TASKS[key]
if key == "liver":
    st.caption("Student coursework. Not a medical device and not for diagnosis.")

try_tab, results_tab = st.tabs(["Test an image", "Training and test results"])

with try_tab:
    left, right = st.columns(2)
    source = left.radio("Image source", ["Sample test image", "Upload my own"], horizontal=True)
    threshold = right.slider("Prediction threshold", 0.05, 0.95, 0.50, 0.05)

    image, truth = None, None
    if source == "Sample test image":
        files = sorted((ROOT / "samples" / key).glob("*_image.png"))
        chosen = left.selectbox("Sample", files, format_func=lambda p: p.name.replace("_image.png", ""))
        with st.expander("Preview all samples"):
            for col, f in zip(st.columns(len(files)), files):
                col.image(str(f), caption=f.name.replace("_image.png", ""))
        image = Image.open(chosen).convert("RGB")
        mask = Image.open(str(chosen).replace("_image.png", "_mask.png")).convert("L")
        truth = np.asarray(mask.resize((SIZE, SIZE), Image.NEAREST)) > 0
    else:
        upload = left.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])
        if upload:
            image = Image.open(upload).convert("RGB")

    if image is None:
        st.info("Upload an image to see its predicted mask.")
    else:
        pred = predict(key, image) >= threshold
        panels = [(image, "Input image")]
        if truth is not None:
            panels.append((to_display(truth, image.size), "Ground truth"))
        panels += [(to_display(pred, image.size), "U-Net prediction"), (overlay(image, pred), "Overlay")]
        for col, (picture, caption) in zip(st.columns(len(panels)), panels):
            col.image(picture, caption=caption)
        stats = st.columns(3)
        stats[0].metric(f"Predicted {task['foreground']} area", f"{pred.mean():.1%}")
        if truth is not None:
            dice, iou = dice_iou(truth, pred)
            stats[1].metric("Dice", f"{dice:.3f}")
            stats[2].metric("IoU", f"{iou:.3f}")
        else:
            st.caption("Dice and IoU need a ground-truth mask, so they are shown for the samples only.")

with results_tab:
    m = task["metrics"]
    st.subheader(f"Test set: {m['n_test']} images")
    for col, (label, name) in zip(st.columns(4), [
        ("Dice (all pixels)", "dice_pooled"), ("IoU (all pixels)", "iou_pooled"),
        ("Pixel accuracy", "pixel_accuracy"), ("Accuracy if all background", "background_accuracy")]):
        col.metric(label, f"{m[name]:.3f}")
    st.caption(f"Mean per image: Dice {m['dice_mean']:.3f}, IoU {m['iou_mean']:.3f}. "
               f"Train/validation/test: {m['n_train']}/{m['n_val']}/{m['n_test']}. Threshold 0.5.")
    st.image(str(ROOT / "results" / f"{key}_curves.png"), caption="Training and validation curves")
    st.image(str(ROOT / "results" / f"{key}_predictions.png"),
             caption="Test images: input, ground truth and U-Net prediction")
    st.caption(f"Data: {task['citation']}")
