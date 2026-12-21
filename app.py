import time

import cv2
import numpy as np
import streamlit as st

# ---------- Kernels (same as the notebook) ----------
BLUR_KERNEL = np.ones((7, 7), dtype=np.float64) / 49

SHARPEN_KERNEL = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
], dtype=np.float64)

EMBOSS_KERNEL = np.array([
    [-2, -1, 0],
    [-1,  0, 1],
    [ 0,  1, 2]
], dtype=np.float64)

EDGE_KERNEL = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=np.float64)

KERNELS = {
    "Blur": BLUR_KERNEL,
    "Sharpen": SHARPEN_KERNEL,
    "Emboss": EMBOSS_KERNEL,
    "Edge Detection": EDGE_KERNEL,
}


# ---------- From scratch (same function as the notebook) ----------
def apply_convolution(image, kernel, clip=True):
    pad = kernel.shape[0] // 2

    padded_image = np.pad(
        image,
        ((pad, pad), (pad, pad), (0, 0)),
        mode="reflect"
    )

    windows = np.lib.stride_tricks.sliding_window_view(
        padded_image,
        kernel.shape,
        axis=(0, 1)
    )

    output = np.einsum("hwcij,ij->hwc", windows, kernel)

    if clip:
        output = np.clip(np.rint(output), 0, 255)
        return output.astype(np.uint8)

    return output


def numpy_effect(image, effect):
    kernel = KERNELS[effect]

    if effect == "Emboss":
        raw = apply_convolution(image, kernel, clip=False)
        return np.clip(raw + 128, 0, 255).astype(np.uint8)

    result = apply_convolution(image, kernel)

    if effect == "Edge Detection":
        return np.max(result, axis=2)

    return result


def opencv_effect(image, effect):
    kernel = KERNELS[effect]

    if effect == "Blur":
        return cv2.blur(image, (7, 7))

    if effect == "Emboss":
        raw = cv2.filter2D(image.astype(np.float64), cv2.CV_64F, kernel)
        return np.clip(raw + 128, 0, 255).astype(np.uint8)

    result = cv2.filter2D(image, -1, kernel)

    if effect == "Edge Detection":
        return np.max(result, axis=2)

    return result


def timed(func, image, effect):
    start = time.perf_counter()
    result = func(image, effect)
    return result, time.perf_counter() - start


def to_png(image):
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return cv2.imencode(".png", image)[1].tobytes()


# ---------- Interface ----------
st.set_page_config(page_title="Kernel Effects Gallery", layout="wide")
st.title("Kernel Effects Gallery")

uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded is None:
    st.info("Upload an image to start.")
    st.stop()

data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)

if image is None:
    st.error("Could not read this image. Please try another file.")
    st.stop()

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

effect = st.selectbox("Choose an effect", list(KERNELS))

with st.spinner("Processing..."):
    numpy_result, numpy_time = timed(numpy_effect, image, effect)
    opencv_result, opencv_time = timed(opencv_effect, image, effect)

left, right = st.columns(2)
left.subheader("Original Image")
left.image(image, width="stretch")
right.subheader(f"Processed Image ({effect})")
right.image(numpy_result, width="stretch")

st.download_button(
    "Download Processed Image",
    data=to_png(numpy_result),
    file_name=f"{effect.lower().replace(' ', '_')}.png",
    mime="image/png",
)

st.header("NumPy vs OpenCV")

left, right = st.columns(2)
left.subheader("NumPy (From Scratch)")
left.image(numpy_result, width="stretch")
left.metric("Execution Time", f"{numpy_time * 1000:.2f} ms")
right.subheader("OpenCV")
right.image(opencv_result, width="stretch")
right.metric("Execution Time", f"{opencv_time * 1000:.2f} ms")

difference = np.abs(numpy_result.astype(np.float64) - opencv_result.astype(np.float64))
left, right = st.columns(2)
left.metric("Mean Absolute Error", f"{difference.mean():.4f}")
right.metric("Maximum Difference", f"{difference.max():.2f}")
