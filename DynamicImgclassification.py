# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 14:54:33 2025

@author: Administrator
"""

# -*- coding: utf-8 -*-
"""
自動分類 DICOM：2ch / 4ch / unknown
信賴度低於 0.90 → 強制分到 unknown
"""

import os
import shutil
import torch
import pydicom
import numpy as np
from torchvision import models, transforms
from PIL import Image

# ------------------------------------------------------------
# 1. Label 名稱
# ------------------------------------------------------------
class_names = ["2ch", "4ch"]

# ------------------------------------------------------------
# 2. 載入模型
# ------------------------------------------------------------
def load_model(weight_path="densenet121_cvus.pth"):
    model = models.densenet121(weights=None)
    model.classifier = torch.nn.Linear(model.classifier.in_features, 2)
    model.load_state_dict(torch.load(weight_path, map_location="cpu"))
    model.eval()
    print("模型載入完成！")
    return model

# ------------------------------------------------------------
# 3. Transform
# ------------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ------------------------------------------------------------
# 4. 單 frame 推論（回傳 label + confidence）
# ------------------------------------------------------------
def predict_frame(model, frame_np):
    try:
        img = Image.fromarray(frame_np).convert("RGB")
        img_tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)

        return class_names[pred.item()], conf.item()
    except:
        return "unknown", 0.0

# ------------------------------------------------------------
# 5. 判斷整個 DICOM（多 frame）
# ------------------------------------------------------------
def classify_dicom(model, dicom_path):
    ds = pydicom.dcmread(dicom_path)

    if not hasattr(ds, "pixel_array"):
        return "unknown", 0.0

    pixel_array = ds.pixel_array

    if pixel_array.ndim == 2:
        pixel_array = np.expand_dims(pixel_array, axis=0)

    total_frames = pixel_array.shape[0]
    print(f"👉 {os.path.basename(dicom_path)} | frame：{total_frames}")

    conf_2ch = []
    conf_4ch = []
    conf_unknown = []

    for i in range(total_frames):
        frame = pixel_array[i]
        label, conf = predict_frame(model, frame)

        if label == "2ch":
            conf_2ch.append(conf)
        elif label == "4ch":
            conf_4ch.append(conf)
        else:
            conf_unknown.append(conf)

    # ---------- 分類邏輯 ----------
    if len(conf_4ch) > 0:
        return "4ch", max(conf_4ch)
    elif len(conf_2ch) > 0:
        return "2ch", max(conf_2ch)
    else:
        return "unknown", max(conf_unknown) if conf_unknown else 0.0

# ------------------------------------------------------------
# 6. 主流程（⚠️輸出位置已改成 hoho）
# ------------------------------------------------------------
def process_folder(model, 
                   root_folder=r"\\10.80.64.22\ai2\Data\source",
                   output_root=r"\\10.80.64.22\ai2\Data\destination"):

    output_2ch = os.path.join(output_root, "2ch")
    output_4ch = os.path.join(output_root, "4ch")
    output_unknown = os.path.join(output_root, "unknown")

    os.makedirs(output_2ch, exist_ok=True)
    os.makedirs(output_4ch, exist_ok=True)
    os.makedirs(output_unknown, exist_ok=True)

    dicom_files = [f for f in os.listdir(root_folder)
                   if f.lower().endswith(".dcm")]

    print(f"📂 發現 {len(dicom_files)} 個 DICOM\n")

    for filename in dicom_files:
        file_path = os.path.join(root_folder, filename)

        pred, conf = classify_dicom(model, file_path)

        # 信賴度不足 99.8 → 強制 unknown
        if conf < 0.998:
            final_pred = "unknown"
        else:
            final_pred = pred

        # 決定複製目標資料夾
        if final_pred == "2ch":
            target = output_2ch
        elif final_pred == "4ch":
            target = output_4ch
        else:
            target = output_unknown

        shutil.copy(file_path, os.path.join(target, filename))
        print(f"✔ {filename} → {pred} | conf={conf:.4f} → 最終分類：{final_pred}")

    print("\n🎉 全部處理完成！")

# ------------------------------------------------------------
# 7. 執行
# ------------------------------------------------------------
if __name__ == "__main__":
    model = load_model("densenet121_cvus_20251201.pth")
    process_folder(model)
