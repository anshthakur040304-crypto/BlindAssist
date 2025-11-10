# # test_currency_model_robust_v2.py
# import tensorflow as tf
# import numpy as np
# import cv2
# import os
# import pyttsx3
# import atexit
# from pathlib import Path
# import json
# import time

# # 🩹 Monkey-patch pyttsx3 cleanup bug (prevents "NoneType has no attribute 'suppress'" error)
# from pyttsx3.driver import DriverProxy
# def safe_del(self):
#     try:
#         if hasattr(self, "_DriverProxy__driver") and self._DriverProxy__driver:
#             self._DriverProxy__driver.stop()
#     except Exception:
#         pass
# DriverProxy.__del__ = safe_del

# # ========== CONFIG ==========
# MODEL_PATH = "currency_model.h5"
# POSSIBLE_TRAIN_DIRS = [
#     "./Train", "./train",
#     "./note_images/Train", "./note_images/train",
#     "./dataset/Train", "./dataset/train"
# ]
# NORMALIZE_DICT = {
#     "Tennote": ("10", "ten rupees"),
#     "Twentynote": ("20", "twenty rupees"),
#     "Fiftynote": ("50", "fifty rupees"),
#     "1Hundrednote": ("100", "one hundred rupees"),
#     "2Hundrednote": ("200", "two hundred rupees"),
#     "5Hundrednote": ("500", "five hundred rupees"),
#     "2Thousandnote": ("2000", "two thousand rupees")
# }
# # ============================

# # --- Load model ---
# if not os.path.exists(MODEL_PATH):
#     raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
# model = tf.keras.models.load_model(MODEL_PATH)
# print("✅ Loaded model:", MODEL_PATH)


# # --- Load class labels ---
# def load_class_labels():
#     if os.path.exists("class_indices.json"):
#         with open("class_indices.json", "r") as f:
#             class_indices = json.load(f)
#         ordered = [None] * len(class_indices)
#         for name, idx in class_indices.items():
#             ordered[idx] = name
#         print("Loaded class order from class_indices.json")
#         return ordered

#     for d in POSSIBLE_TRAIN_DIRS:
#         if os.path.exists(d) and os.path.isdir(d):
#             subdirs = sorted([p.name for p in Path(d).iterdir() if p.is_dir()])
#             if subdirs:
#                 print(f"Detected training subdirs in {d}: {subdirs}")
#                 return subdirs

#     num_classes = model.output_shape[-1]
#     print(f"⚠️ Could not detect dataset folders. Assuming {num_classes} classes.")
#     return [str(i) for i in range(num_classes)]


# class_labels = load_class_labels()
# print("Final class_labels (index -> name):", class_labels)


# # --- Map readable labels ---
# def readable_label(name):
#     if name in NORMALIZE_DICT:
#         return NORMALIZE_DICT[name]
#     s = name.lower()
#     if "ten" in s: return ("10", "ten rupees")
#     if "twenty" in s: return ("20", "twenty rupees")
#     if "fifty" in s: return ("50", "fifty rupees")
#     if "2000" in s or "thousand" in s: return ("2000", "two thousand rupees")
#     if "hundred" in s:
#         if "5" in s or "five" in s: return ("500", "five hundred rupees")
#         if "2" in s or "two" in s: return ("200", "two hundred rupees")
#         return ("100", "one hundred rupees")
#     return (name, f"{name} rupees")


# index_to_spoken = {}
# for idx, name in enumerate(class_labels):
#     num_str, spoken = readable_label(name)
#     index_to_spoken[idx] = {"folder_name": name, "num": num_str, "spoken": spoken}


# print("\nIndex -> mapping:")
# for k, v in index_to_spoken.items():
#     print(f"{k}: {v}")


# # --- Init TTS engine ---
# try:
#     engine = pyttsx3.init()
#     engine.setProperty('rate', 150)
# except Exception as e:
#     print("⚠️ pyttsx3 init failed:", e)
#     engine = None


# def cleanup_tts():
#     try:
#         if engine:
#             engine.stop()
#     except Exception:
#         pass


# atexit.register(cleanup_tts)


# # --- Prediction helper ---
# def predict_currency_from_image(img):
#     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
#     img_resized = cv2.resize(img_rgb, (128, 128))
#     img_norm = img_resized.astype(np.float32) / 255.0
#     preds = model.predict(np.expand_dims(img_norm, axis=0), verbose=0)
#     prob = np.max(preds)
#     idx = int(np.argmax(preds))
#     return idx, prob, preds.flatten()


# # --- Mode selection ---
# mode = input("Type '1' for single image or '2' for webcam: ").strip()

# # ========== SINGLE IMAGE MODE ==========
# if mode == '1':
#     img_path = input("Enter image path: ").strip('"')
#     if not os.path.exists(img_path):
#         print("❌ File not found:", img_path)
#         raise SystemExit

#     img = cv2.imread(img_path)
#     idx, prob, all_probs = predict_currency_from_image(img)
#     mapping = index_to_spoken.get(idx, {"folder_name": class_labels[idx], "num": class_labels[idx], "spoken": class_labels[idx]})
#     print(f"🪙 Predicted folder: {mapping['folder_name']}  |  numeric: {mapping['num']}  |  confidence: {prob:.3f}")
#     print("Top-3 predictions:")
#     top3 = np.argsort(-all_probs)[:3]
#     for t in top3:
#         m = index_to_spoken.get(t, {"folder_name": class_labels[t]})
#         print(f"  {t}: {m['folder_name']} ({all_probs[t]:.3f})")

#     # Speak result
#     if engine:
#         try:
#             engine.say(mapping['spoken'])
#             engine.runAndWait()
#             engine.stop()
#         except Exception as e:
#             print("TTS warning:", e)

# # ========== WEBCAM MODE ==========
# elif mode == '2':
#     cap = cv2.VideoCapture(0)
#     if not cap.isOpened():
#         print("❌ Cannot open webcam.")
#         raise SystemExit

#     print("🎥 Webcam running. Press 's' to speak, 'q' to quit.")
#     last_label = None
#     last_time = 0

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         idx, prob, _ = predict_currency_from_image(frame)
#         mapping = index_to_spoken.get(idx, {"folder_name": class_labels[idx], "spoken": class_labels[idx]})
#         text = f"{mapping['num']} Rs ({prob:.2f})"
#         cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
#         cv2.imshow("Currency Recognition - Press 's' to speak", frame)

#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break

#         # speak on demand or label change every 3 sec
#         if (key == ord('s')) or ((mapping['folder_name'] != last_label) and (time.time() - last_time > 3) and prob > 0.6):
#             if engine:
#                 try:
#                     engine.say(mapping['spoken'])
#                     engine.runAndWait()
#                     engine.stop()
#                 except Exception as e:
#                     print("TTS warning:", e)
#             last_label = mapping['folder_name']
#             last_time = time.time()

#     cap.release()
#     cv2.destroyAllWindows()

# else:
#     print("Invalid mode. Choose 1 or 2.")

# cleanup_tts()

# test_currency_model_robust_v2.py
import tensorflow as tf
import numpy as np
import cv2
import os
import pyttsx3
import atexit
from pathlib import Path
import json
import time

# 🩹 Monkey-patch pyttsx3 cleanup bug (prevents "NoneType has no attribute 'suppress'" error)
from pyttsx3.driver import DriverProxy
def safe_del(self):
    try:
        if hasattr(self, "_DriverProxy__driver") and self._DriverProxy__driver:
            self._DriverProxy__driver.stop()
    except Exception:
        pass
DriverProxy.__del__ = safe_del

# ========== CONFIG ==========
MODEL_PATH = "currency_model.h5"
POSSIBLE_TRAIN_DIRS = [
    "./Train", "./train",
    "./note_images/Train", "./note_images/train",
    "./dataset/Train", "./dataset/train"
]
NORMALIZE_DICT = {
    "Tennote": ("10", "ten rupees"),
    "Twentynote": ("20", "twenty rupees"),
    "Fiftynote": ("50", "fifty rupees"),
    "1Hundrednote": ("100", "one hundred rupees"),
    "2Hundrednote": ("200", "two hundred rupees"),
    "5Hundrednote": ("500", "five hundred rupees"),
    "2Thousandnote": ("2000", "two thousand rupees")
}
# ============================

# --- Load model ---
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Loaded model:", MODEL_PATH)


# --- Load class labels ---
def load_class_labels():
    if os.path.exists("class_indices.json"):
        with open("class_indices.json", "r") as f:
            class_indices = json.load(f)
        ordered = [None] * len(class_indices)
        for name, idx in class_indices.items():
            ordered[idx] = name
        print("Loaded class order from class_indices.json")
        return ordered

    for d in POSSIBLE_TRAIN_DIRS:
        if os.path.exists(d) and os.path.isdir(d):
            subdirs = sorted([p.name for p in Path(d).iterdir() if p.is_dir()])
            if subdirs:
                print(f"Detected training subdirs in {d}: {subdirs}")
                return subdirs

    num_classes = model.output_shape[-1]
    print(f"⚠️ Could not detect dataset folders. Assuming {num_classes} classes.")
    return [str(i) for i in range(num_classes)]


class_labels = load_class_labels()
print("Final class_labels (index -> name):", class_labels)


# --- Map readable labels ---
def readable_label(name):
    if name in NORMALIZE_DICT:
        return NORMALIZE_DICT[name]
    s = name.lower()
    if "ten" in s: return ("10", "ten rupees")
    if "twenty" in s: return ("20", "twenty rupees")
    if "fifty" in s: return ("50", "fifty rupees")
    if "2000" in s or "thousand" in s: return ("2000", "two thousand rupees")
    if "hundred" in s:
        if "5" in s or "five" in s: return ("500", "five hundred rupees")
        if "2" in s or "two" in s: return ("200", "two hundred rupees")
        return ("100", "one hundred rupees")
    return (name, f"{name} rupees")


index_to_spoken = {}
for idx, name in enumerate(class_labels):
    num_str, spoken = readable_label(name)
    index_to_spoken[idx] = {"folder_name": name, "num": num_str, "spoken": spoken}

print("\nIndex -> mapping:")
for k, v in index_to_spoken.items():
    print(f"{k}: {v}")


# --- Init TTS engine ---
try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
except Exception as e:
    print("⚠️ pyttsx3 init failed:", e)
    engine = None

# --- Helper speak function ---
def speak(text):
    if engine:
        try:
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print("TTS warning:", e)

def cleanup_tts():
    try:
        if engine:
            engine.stop()
    except:
        pass

atexit.register(cleanup_tts)


# --- Prediction helper ---
def predict_currency_from_image(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img
    img_resized = cv2.resize(img_rgb, (128, 128))
    img_norm = img_resized.astype(np.float32) / 255.0
    preds = model.predict(np.expand_dims(img_norm, axis=0), verbose=0)
    prob = np.max(preds)
    idx = int(np.argmax(preds))
    return idx, prob, preds.flatten()


# --- Mode selection ---
mode = input("Type '1' for single image or '2' for webcam: ").strip()

# ========== SINGLE IMAGE MODE ==========
if mode == '1':
    img_path = input("Enter image path: ").strip('"')
    if not os.path.exists(img_path):
        print("❌ File not found:", img_path)
        raise SystemExit

    img = cv2.imread(img_path)
    idx, prob, all_probs = predict_currency_from_image(img)
    mapping = index_to_spoken.get(idx, {"folder_name": class_labels[idx], "num": class_labels[idx], "spoken": class_labels[idx]})
    print(f"🪙 Predicted folder: {mapping['folder_name']}  |  numeric: {mapping['num']}  |  confidence: {prob:.3f}")

    print("Top-3 predictions:")
    top3 = np.argsort(-all_probs)[:3]
    for t in top3:
        m = index_to_spoken.get(t, {"folder_name": class_labels[t]})
        print(f"  {t}: {m['folder_name']} ({all_probs[t]:.3f})")

    speak(mapping['spoken'])


# ========== WEBCAM MODE ==========
elif mode == '2':
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam.")
        raise SystemExit

    print("🎥 Webcam running. Press 's' to speak, 'q' to quit.")
    last_label = None
    last_time = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        idx, prob, _ = predict_currency_from_image(frame)
        mapping = index_to_spoken.get(idx, {"folder_name": class_labels[idx], "spoken": class_labels[idx]})

        text = f"{mapping['num']} Rs ({prob:.2f})"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Currency Recognition - Press 's' to speak", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        # Speak on demand
        if key == ord('s'):
            speak(mapping['spoken'])

        # Auto speak if changed + stable
        if (mapping['folder_name'] != last_label) and (time.time() - last_time > 3) and prob > 0.6:
            speak(mapping['spoken'])
            last_label = mapping['folder_name']
            last_time = time.time()

    cap.release()
    cv2.destroyAllWindows()

else:
    print("Invalid mode. Choose 1 or 2.")

cleanup_tts()
