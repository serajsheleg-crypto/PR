import os
import cv2
import numpy as np
import pytesseract  # مكتبة OCR

# ---------------------------
# حدد مسار tesseract.exe
# ---------------------------
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------------------
# المسارات
# ---------------------------
SRC_DIR = "dataset"
BASE_DST = "processed"
IMP_DIR = os.path.join(BASE_DST, "imp")
NOT_IMP_DIR = os.path.join(BASE_DST, "not_imp")

os.makedirs(IMP_DIR, exist_ok=True)
os.makedirs(NOT_IMP_DIR, exist_ok=True)

# ---------------------------
# كشف النصوص باستخدام OCR
# ---------------------------
def detect_text_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # OCR يعطي bounding boxes لكل كلمة
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)

    mask = np.zeros_like(gray)

    for i, text in enumerate(data['text']):
        if text.strip() != "":
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

    return mask

# ---------------------------
# نسبة النصوص
# ---------------------------
def compute_text_ratio(mask):
    return np.sum(mask > 0) / mask.size

# ---------------------------
# إبقاء النص واضح وطمس الخلفية
# ---------------------------
def preserve_text_reduce_others(img):
    raw_mask = detect_text_mask(img)
    soft_mask = cv2.GaussianBlur(raw_mask, (7, 7), 0)
    blurred = cv2.GaussianBlur(img, (25, 25), 0)

    mask_f = soft_mask.astype(np.float32) / 255.0
    mask_f = cv2.merge([mask_f, mask_f, mask_f])

    result = (img * mask_f + blurred * (1 - mask_f)).astype(np.uint8)
    return result, raw_mask

# ---------------------------
# المعالجة والتصنيف
# ---------------------------
TEXT_THRESHOLD = 0.01  # لأن OCR قد يكتشف حتى نصوص صغيرة

images = [f for f in os.listdir(SRC_DIR)
          if f.lower().endswith((".jpg", ".jpeg", ".png"))]

for img_name in images:
    src_path = os.path.join(SRC_DIR, img_name)
    img = cv2.imread(src_path)
    if img is None:
        continue

    processed, text_mask = preserve_text_reduce_others(img)
    text_ratio = compute_text_ratio(text_mask)

    if text_ratio >= TEXT_THRESHOLD:
        dst = os.path.join(IMP_DIR, img_name)
        label = "IMPORTANT (TEXT)"
    else:
        dst = os.path.join(NOT_IMP_DIR, img_name)
        label = "NOT IMPORTANT"

    cv2.imwrite(dst, processed)
    print(f"{img_name} → {label} | text_ratio={text_ratio:.3f}")
