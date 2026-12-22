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
    # true convolution: rotate the kernel by 180 degrees
    kernel = np.flip(kernel)

    pad = kernel.shape[0] // 2

    padded_image = np.pad(
        image,
        ((pad, pad), (pad, pad), (0, 0)),
        mode="edge"  # replicate padding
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
    # filter2D does not flip, so give it the flipped kernel
    kernel = cv2.flip(KERNELS[effect], -1)

    if effect == "Blur":
        return cv2.blur(image, (7, 7), borderType=cv2.BORDER_REPLICATE)

    if effect == "Emboss":
        raw = cv2.filter2D(image.astype(np.float64), cv2.CV_64F, kernel, borderType=cv2.BORDER_REPLICATE)
        return np.clip(raw + 128, 0, 255).astype(np.uint8)

    result = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)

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
st.set_page_config(page_title="Kernel Effects Gallery", page_icon="🎨", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 10% 0%, rgba(124,58,237,.28), transparent 40%),
        radial-gradient(circle at 95% 15%, rgba(6,182,212,.20), transparent 40%),
        #0b1020;
    color: #e8ecf8;
}
.stApp, .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label, .stApp button {
    font-family: 'Poppins', sans-serif;
}
.stApp p, .stApp label, .stApp h3 {color: #e8ecf8;}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 4rem; max-width: 1100px;}

.hero {text-align: center; padding: 10px 0 28px;}
.hero h1 {
    font-size: clamp(2rem, 5vw, 3.4rem); font-weight: 800; margin: 0; padding: 0;
    background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
    -webkit-background-clip: text; background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {color: #9aa6c7 !important; margin-top: 8px;}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(255,255,255,.04);
    border: 2px dashed #7c6cf0; border-radius: 18px; padding: 22px;
}
[data-testid="stFileUploader"] small, [data-testid="stFileUploader"] span {color: #c3cbe6;}
.stApp [data-testid="stFileUploader"] button {
    background: #1b2342; color: #fff; border: 1px solid #7c6cf0;
}

/* effect selector shown as pills */
.stElementContainer:has([data-testid="stRadio"]), [data-testid="stRadio"] {width: 100% !important;}
[data-testid="stRadio"] {display: flex; flex-direction: column; align-items: center;}
[data-testid="stRadioGroup"] {gap: 12px; justify-content: center; width: 100%;}
[data-testid="stRadioOption"] {
    background: #151c36; border: 1px solid #2c3660; border-radius: 999px;
    padding: 10px 22px; margin: 0; cursor: pointer;
}
[data-testid="stRadioOption"] > div > div:first-child {display: none;}
[data-testid="stRadioOption"][data-selected="true"] {
    background: linear-gradient(90deg, #6d28d9, #0891b2); border-color: transparent;
}

.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin: 18px 0;}
.card {background: rgba(255,255,255,.05); border: 1px solid #2c3660; border-radius: 18px; padding: 20px; text-align: center;}
.card .icon {font-size: 2.2rem;}
.card .title {font-weight: 600; margin: 6px 0;}
.card .text {color: #9aa6c7; font-size: .85rem;}
.card .value {font-size: 1.6rem; font-weight: 800; color: #22d3ee;}

.label {text-align: center; font-weight: 600; letter-spacing: .5px; margin-bottom: 6px;}
[data-testid="stImage"] img {border-radius: 16px; border: 1px solid #2c3660;}

.stApp .stDownloadButton button {
    background: linear-gradient(90deg, #7c3aed, #06b6d4);
    color: #fff; border: 0; border-radius: 999px; padding: 12px; font-weight: 600;
}
.stApp [data-baseweb="tab-list"], .stApp [role="tablist"] {justify-content: center;}

.kernel {display: grid; gap: 6px; width: fit-content; margin: 16px auto;}
.kernel div {
    width: 58px; height: 46px; display: flex; align-items: center; justify-content: center;
    background: #151c36; border: 1px solid #2c3660; border-radius: 10px; font-weight: 600;
}
</style>
<div class="hero">
    <h1>Kernel Effects Gallery</h1>
    <p>Convolution from scratch with NumPy, compared with OpenCV</p>
</div>
""", unsafe_allow_html=True)

INFO = {
    "Blur": ("🌫️", "Smooths details using a 7×7 average."),
    "Sharpen": ("🔪", "Makes edges and details crisper."),
    "Emboss": ("🗿", "Gives a raised, 3D-like look."),
    "Edge Detection": ("📐", "Shows the outlines only."),
}


def cards(items):
    html = "".join(f'<div class="card">{item}</div>' for item in items)
    st.markdown(f'<div class="grid">{html}</div>', unsafe_allow_html=True)


def picture(column, title, result):
    column.markdown(f'<div class="label">{title}</div>', unsafe_allow_html=True)
    column.image(result, width="stretch")


uploaded = st.file_uploader(
    "Upload Image", type=["png", "jpg", "jpeg", "bmp"], label_visibility="collapsed"
)

if uploaded is None:
    cards(
        f'<div class="icon">{icon}</div><div class="title">{name}</div><div class="text">{text}</div>'
        for name, (icon, text) in INFO.items()
    )
    st.stop()

data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
image = cv2.imdecode(data, cv2.IMREAD_COLOR)

if image is None:
    st.error("Could not read this image. Please try another file.")
    st.stop()

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

effect = st.radio(
    "Choose an effect",
    list(KERNELS),
    format_func=lambda name: f"{INFO[name][0]} {name}",
    horizontal=True,
    label_visibility="collapsed",
)

with st.spinner("Processing..."):
    numpy_result, numpy_time = timed(numpy_effect, image, effect)
    opencv_result, opencv_time = timed(opencv_effect, image, effect)

left, right = st.columns(2, gap="large")
picture(left, "Original", image)
picture(right, effect, numpy_result)

st.download_button(
    "⬇️ Download Processed Image",
    data=to_png(numpy_result),
    file_name=f"{effect.lower().replace(' ', '_')}.png",
    mime="image/png",
    width="stretch",
)

difference = np.abs(
    numpy_result.astype(np.float64) - opencv_result.astype(np.float64)
)

cards(
    f'<div class="text">{title}</div><div class="value">{value}</div>'
    for title, value in [
        ("⏱️ NumPy time", f"{numpy_time * 1000:.1f} ms"),
        ("⚡ OpenCV time", f"{opencv_time * 1000:.1f} ms"),
        ("Mean Absolute Error", f"{difference.mean():.4f}"),
        ("Maximum Difference", f"{difference.max():.0f}"),
    ]
)

compare_tab, kernel_tab = st.tabs(["⚖️ NumPy vs OpenCV", "🔢 Kernel"])

with compare_tab:
    # black = identical, bright = different
    diff_image = np.clip(difference * 255, 0, 255).astype(np.uint8)
    one, two, three = st.columns(3)
    picture(one, "NumPy (From Scratch)", numpy_result)
    picture(two, "OpenCV", opencv_result)
    picture(three, "Difference", diff_image)

    verdict = (
        "✅ NumPy and OpenCV results are identical."
        if difference.max() == 0
        else "⚠️ The two results are not identical."
    )

    faster, ratio = (
        ("OpenCV", numpy_time / opencv_time)
        if opencv_time <= numpy_time
        else ("NumPy", opencv_time / numpy_time)
    )
    cards([
        f'<div class="title">{verdict}</div>'
        f'<div class="text">⚡ {faster} was {ratio:.1f}× faster in this run.</div>'
    ])

with kernel_tab:
    kernel = KERNELS[effect]
    cells = "".join(
        f"<div>{'1/49' if effect == 'Blur' else int(v)}</div>" for v in kernel.ravel()
    )
    st.markdown(
        f'<div class="kernel" style="grid-template-columns: repeat({kernel.shape[1]}, 58px)">{cells}</div>',
        unsafe_allow_html=True,
    )
