import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input, Concatenate, Conv2D, MaxPooling2D, \
    Reshape
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils import class_weight
import pytesseract

# ----------------------------
# 1. الإعدادات (Configurations)
# ----------------------------
DATA_DIR = "processed"
IMP_DIR = os.path.join(DATA_DIR, "imp")
NOT_IMP_DIR = os.path.join(DATA_DIR, "not_imp")
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 3  # زدنا عدد الدورات مع استخدام التوقف المبكر
MODEL_OUT = "models/tile_classifier_ocr.keras"

os.makedirs("models", exist_ok=True)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# ----------------------------
# 2. معالجة النصوص (OCR Logic)
# ----------------------------
def detect_text_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # تحسين الصورة قبل OCR لزيادة الدقة
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
    mask = np.zeros_like(gray)
    for i, text in enumerate(data['text']):
        if text.strip() != "":
            x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
            cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)
    mask = cv2.resize(mask, IMG_SIZE)
    return mask.astype(np.float32) / 255.0


# ----------------------------
# 3. مولد البيانات (Clean Data Generator)
# ----------------------------
class OCRDataGenerator(tf.keras.utils.Sequence):
    def __init__(self, file_list, labels, batch_size=BATCH_SIZE, img_size=IMG_SIZE, shuffle=True):
        self.file_list = np.array(file_list)
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        self.on_epoch_end()

    def __len__(self):
        return int(np.floor(len(self.file_list) / self.batch_size))

    def on_epoch_end(self):
        self.indexes = np.arange(len(self.file_list))
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def __getitem__(self, index):
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_files = [self.file_list[k] for k in indexes]

        X, y = [], []
        for i, path in enumerate(batch_files):
            img = cv2.imread(path)
            if img is None: continue
            img = cv2.resize(img, self.img_size)
            mask = detect_text_mask(img)
            img_norm = img.astype(np.float32) / 255.0
            # دمج القنوات (RGB + OCR Mask)
            img_4ch = np.dstack([img_norm, mask])
            X.append(img_4ch)
            y.append(self.labels[indexes[i]])

        return np.array(X), np.array(y)


# ----------------------------
# 4. بناء النموذج المطور (Advanced Model Architecture)
# ----------------------------
def build_model(input_shape=(128, 128, 4)):
    input_tensor = Input(shape=input_shape)
    rgb_input = input_tensor[..., :3]
    ocr_input = input_tensor[..., 3:]

    # فرع الصور (MobileNetV2)
    base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(128, 128, 3))
    x = base(rgb_input)
    x = GlobalAveragePooling2D()(x)

    # فرع الـ OCR (لتعلم مكان النص)
    y = Reshape((128, 128, 1))(ocr_input)
    y = Conv2D(16, (3, 3), activation='relu')(y)
    y = MaxPooling2D((2, 2))(y)
    y = GlobalAveragePooling2D()(y)

    # الدمج
    combined = Concatenate()([x, y])
    z = Dense(256, activation="relu")(combined)
    z = Dropout(0.4)(z)  # حماية من Overfitting
    z = Dense(64, activation="relu")(z)
    out = Dense(1, activation="sigmoid")(z)

    model = Model(inputs=input_tensor, outputs=out)

    # تجميد جزئي
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(optimizer=Adam(1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    return model


# ----------------------------
# 5. التدريب (Training Execution)
# ----------------------------
def main():
    # تجهيز الملفات
    imp_files = [os.path.join(IMP_DIR, f) for f in os.listdir(IMP_DIR) if f.lower().endswith(('.png', '.jpg'))]
    not_imp_files = [os.path.join(NOT_IMP_DIR, f) for f in os.listdir(NOT_IMP_DIR) if
                     f.lower().endswith(('.png', '.jpg'))]

    files = imp_files + not_imp_files
    labels = [1] * len(imp_files) + [0] * len(not_imp_files)

    # حساب أوزان الفئات (حل مشكلة "تجاهل المهم")
    weights = class_weight.compute_class_weight('balanced', classes=np.unique(labels), y=labels)
    cw_dict = {i: weights[i] for i in range(len(weights))}

    # التقسيم
    indices = np.arange(len(files))
    np.random.shuffle(indices)
    split = int(0.8 * len(indices))

    train_gen = OCRDataGenerator([files[i] for i in indices[:split]], [labels[i] for i in indices[:split]])
    val_gen = OCRDataGenerator([files[i] for i in indices[split:]], [labels[i] for i in indices[split:]], shuffle=False)

    model = build_model()

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=cw_dict,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=2),
            ModelCheckpoint(MODEL_OUT, save_best_only=True)
        ]
    )
    print("Training Complete. Model Saved.")


if __name__ == "__main__":
    main()