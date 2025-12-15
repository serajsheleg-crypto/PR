# streamlit_app_pretty_rgba_high_low.py
import os
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.models import load_model

# ----------------------------
# 1. الإعدادات العامة (Configuration)
# ----------------------------
MODEL_PATH = "models/tile_classifier_ocr.keras"
TILE_SIZE = 64
CLASS_INPUT_SIZE = (128, 128)
INTERP_HIGH = cv2.INTER_LANCZOS4
INTERP_LOW = cv2.INTER_LINEAR

os.makedirs("outputs", exist_ok=True)


# ----------------------------
# 2. وظائف التحميل والمعالجة (Core Functions)
# ----------------------------

def load_trained_model(path=MODEL_PATH):
    if not os.path.exists(path):
        st.error(f"Model not found at {path}. Train first.")
        return None
    return load_model(path)


def image_to_tiles(img, tile_size=TILE_SIZE):
    h, w = img.shape[:2]
    tiles, coords = [], []
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tile = img[y:y + tile_size, x:x + tile_size]
            th, tw = tile.shape[:2]
            if th != tile_size or tw != tile_size:
                pad = np.zeros((tile_size, tile_size, 4), dtype=img.dtype)
                pad[0:th, 0:tw, :] = tile
                tile = pad
            tiles.append(tile)
            coords.append((x, y))
    return tiles, coords, (w, h)


def classify_tiles(model, tiles):
    batch = np.array([cv2.resize(t, CLASS_INPUT_SIZE) / 255.0 for t in tiles], dtype=np.float32)
    return model.predict(batch, verbose=0).flatten()


def adapt_tile(tile, prob, high_th, scale_high, scale_low):
    if prob >= high_th:
        scale, interp = scale_high, INTERP_HIGH
    else:
        scale, interp = scale_low, INTERP_LOW
    h, w = tile.shape[:2]
    new_h, new_w = max(1, int(h * scale)), max(1, int(w * scale))
    small = cv2.resize(tile, (new_w, new_h), interpolation=interp)
    restored = cv2.resize(small, (w, h), interpolation=interp)
    return restored


def tiles_to_image(tiles_resized, coords, orig_size):
    w, h = orig_size
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    for idx, (x, y) in enumerate(coords):
        tile = tiles_resized[idx]
        y_end, x_end = min(y + TILE_SIZE, h), min(x + TILE_SIZE, w)
        canvas[y:y_end, x:x_end, :] = tile[0:(y_end - y), 0:(x_end - x), :]
    return canvas


# ----------------------------
# 3. واجهة المستخدم (Streamlit UI)
# ----------------------------
st.set_page_config(page_title="Adaptive Compression Tool", layout="wide")
st.title("️ Adaptive Resolution & Smart Compression")
st.markdown("تحسين ضغط الصور بذكاء عبر تقليل دقة المناطق غير المهمة والحفاظ على جودة المناطق الحيوية.")

model = load_trained_model()
if model is None: st.stop()

# القائمة الجانبية للإعدادات
st.sidebar.header("⚙️ Settings")
high_th = st.sidebar.slider("High Importance Threshold", 0.0, 1.0, 0.6)
scale_high = st.sidebar.slider("High Quality Scale", 0.1, 1.0, 1.0)
scale_low = st.sidebar.slider("Low Quality Scale", 0.1, 1.0, 0.4)
jpeg_quality = st.sidebar.slider("Final JPEG Quality", 10, 100, 85)

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    # 1. معالجة الصورة
    img_np = np.array(Image.open(uploaded_file).convert("RGBA"))
    with st.spinner('Processing tiles and classifying...'):
        tiles, coords, orig_size = image_to_tiles(img_np)
        preds = classify_tiles(model, tiles)
        tiles_resized = [adapt_tile(t, p, high_th, scale_high, scale_low) for t, p in zip(tiles, preds)]
        result_img = tiles_to_image(tiles_resized, coords, orig_size)

    # 2. عرض الصور جنبًا إلى جنب
    col_img1, col_img2 = st.columns(2)
    col_img1.image(img_np[..., :3], caption="Original Image")
    col_img2.image(result_img[..., :3], caption="Adaptive Result")

    # 3. حفظ وحساب الأحجام
    out_path = os.path.join("outputs", f"compressed_{uploaded_file.name.split('.')[0]}.jpg")
    orig_temp = os.path.join("outputs", "orig_temp.jpg")

    # حفظ النسخة المضغوطة والأصلية للمقارنة
    Image.fromarray(result_img[..., :3]).save(out_path, format="JPEG", quality=jpeg_quality)
    Image.fromarray(img_np[..., :3]).save(orig_temp, format="JPEG", quality=100)

    size_old = os.path.getsize(orig_temp) / 1024
    size_new = os.path.getsize(out_path) / 1024
    reduction = ((size_old - size_new) / size_old) * 100
    os.remove(orig_temp)

    # 4. عرض إحصائيات الضغط (الإضافة الجديدة)
    st.markdown("---")
    st.header("📊 Compression Statistics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Original Size", f"{size_old:.1f} KB")
    m2.metric("Compressed Size", f"{size_new:.1f} KB", f"-{reduction:.1f}%")
    m3.metric("High-Res Tiles", f"{np.sum(preds >= high_th)}", f"Total: {len(preds)}")

    # شريط التقدم البصري للتوفير
    st.write("**Space Utilization:**")
    st.progress(int(size_new / size_old * 100) / 100)
    st.caption(f"الصورة الجديدة تستهلك {int(size_new / size_old * 100)}% فقط من مساحة الصورة الأصلية.")

    # 5. زر التحميل وخريطة الأهمية
    col_btn1, col_btn2 = st.columns([1, 2])
    with col_btn1:
        with open(out_path, "rb") as f:
            st.download_button("📥 Download Compressed Image", f, file_name=out_path, mime="image/jpeg")

    with st.expander("🔥 View Importance Heatmap Overlay"):
        heatmap = np.zeros_like(img_np[..., :3])
        for (x, y), p in zip(coords, preds):
            if p >= high_th:
                heatmap[y:y + TILE_SIZE, x:x + TILE_SIZE, 0] = int(p * 255)
        overlay = cv2.addWeighted(img_np[..., :3], 0.7, heatmap, 0.3, 0)
        st.image(overlay, caption="Red areas = High importance regions")