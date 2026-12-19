"""
Flask Web Server & REST API for NeuroScan Brain Tumor Detection

Endpoints:
- GET  /             Serves index.html
- GET  /api/health   Returns server and model status
- POST /api/predict  Accepts MRI image (multipart 'file'/'image' or JSON base64)
                     Returns classification, Grad-CAM heatmap, overlay, and focus metrics
"""

import base64
import os
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

MODEL = None
MODEL_LOADED = False
MODEL_PATH = os.environ.get("MODEL_PATH", "best_brain_tumor_vgg16.h5")

COLORMAP_MAP = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "turbo": cv2.COLORMAP_TURBO,
}


def load_inference_model():
    global MODEL, MODEL_LOADED
    if os.path.exists(MODEL_PATH):
        try:
            import tensorflow as tf

            MODEL = tf.keras.models.load_model(MODEL_PATH)
            MODEL_LOADED = True
            print(f"[SUCCESS] Loaded trained model from '{MODEL_PATH}'")
        except Exception as exc:
            print(f"[WARNING] Could not load model '{MODEL_PATH}': {exc}")
            MODEL_LOADED = False
    else:
        print(f"[INFO] '{MODEL_PATH}' not found. Starting in heuristic demo mode.")
        MODEL_LOADED = False


def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Invalid image file format.")

    img_resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_normalized = img_rgb.astype(np.float32) / 255.0
    img_tensor = np.expand_dims(img_normalized, axis=0)
    return img_bgr, img_resized, img_tensor


def encode_image_base64(img):
    _, buffer = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buffer).decode("utf-8")


def infer_and_generate_gradcam(img_resized_bgr, img_tensor, threshold=0.20, alpha=0.40, colormap="jet"):
    global MODEL, MODEL_LOADED
    start_time = time.time()
    threshold = float(np.clip(threshold, 0.0, 0.85))
    alpha = float(np.clip(alpha, 0.0, 1.0))
    cv_cmap = COLORMAP_MAP.get(str(colormap).lower(), cv2.COLORMAP_JET)

    if MODEL_LOADED and MODEL is not None:
        from gradcam import generate_gradcam_overlay, get_gradcam_heatmap, locate_tumor_focus

        raw_heatmap, pred_score = get_gradcam_heatmap(MODEL, img_tensor)
        is_tumor = bool(pred_score > 0.5)
        conf_percentage = (pred_score if is_tumor else (1.0 - pred_score)) * 100.0
        colored_cam_bgr, overlay_bgr, _ = generate_gradcam_overlay(
            img_resized_bgr, raw_heatmap, alpha=alpha, colormap=colormap, threshold=threshold
        )
        focus = locate_tumor_focus(raw_heatmap, threshold=max(0.25, threshold))
        mode = "vgg16_gradcam"
    else:
        gray = cv2.cvtColor(img_resized_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        center_x, center_y = w // 2, h // 2

        mask = np.zeros_like(gray)
        cv2.ellipse(mask, (center_x, center_y + 2), (84, 94), 0, 0, 360, 255, -1)
        brain_pixels = cv2.bitwise_and(gray, gray, mask=mask)

        left_half = brain_pixels[:, :center_x]
        right_half = brain_pixels[:, center_x:]

        left_mean = float(np.mean(left_half[left_half > 20])) if np.any(left_half > 20) else 0.0
        right_mean = float(np.mean(right_half[right_half > 20])) if np.any(right_half > 20) else 0.0
        asymmetry = abs(left_mean - right_mean) / (max(left_mean, right_mean) + 1e-5)

        _, max_val, _, max_loc = cv2.minMaxLoc(brain_pixels)
        is_tumor = bool((max_val > 185 and asymmetry > 0.08) or (max_val > 215))

        raw_heatmap = np.zeros((224, 224), dtype=np.float32)
        if is_tumor:
            cx, cy = max_loc
            sigma = 24.0
            y_coords, x_coords = np.ogrid[:224, :224]
            dist_sq = (x_coords - cx) ** 2 + (y_coords - cy) ** 2
            raw_heatmap = np.exp(-dist_sq / (2.0 * sigma * sigma)).astype(np.float32)
            conf_percentage = min(99.2, max(60.0, 60.0 + asymmetry * 220.0 + max(0.0, max_val - 175.0) * 0.25))
        else:
            y_coords, x_coords = np.ogrid[:224, :224]
            dist_sq = (x_coords - center_x) ** 2 + (y_coords - center_y) ** 2
            inside = dist_sq < (75 ** 2)
            raw_heatmap[inside] = 0.12 * np.abs(np.sin(x_coords[inside] * 0.08 + y_coords[inside] * 0.08))
            conf_percentage = min(96.0, max(70.0, 70.0 + max(0.0, (1.0 - asymmetry * 6.0) * 26.0)))
            cx, cy = center_x, center_y

        pred_score = (conf_percentage / 100.0) if is_tumor else (1.0 - conf_percentage / 100.0)
        thresh_map = np.where(raw_heatmap >= threshold, (raw_heatmap - threshold) / (1.0 - threshold), 0.0)
        thresh_map = np.clip(thresh_map, 0.0, 1.0)
        heatmap_uint8 = np.uint8(255 * thresh_map)
        colored_cam_bgr = cv2.applyColorMap(heatmap_uint8, cv_cmap)

        active_mask = (thresh_map > 0)[..., np.newaxis]
        blended = cv2.addWeighted(img_resized_bgr, 1.0 - alpha, colored_cam_bgr, alpha, 0)
        overlay_bgr = np.where(active_mask, blended, img_resized_bgr).astype(np.uint8)

        area_pct = round(min(100.0, (np.pi * 24 * 24) / (np.pi * 85 * 95) * 100.0), 1) if is_tumor else 0.0
        focus = {
            "centroid": (int(cx), int(cy)),
            "bounding_box": (int(max(0, cx - 24)), int(max(0, cy - 24)), 48, 48),
            "area_percent": area_pct,
        }
        mode = "heuristic_demo"

    latency_ms = round((time.time() - start_time) * 1000.0, 1)

    if is_tumor and focus:
        cx, cy = focus["centroid"]
        hemisphere = "Left" if cx < 104 else ("Right" if cx > 120 else "Midline")
        lobe = "Frontal Lobe" if cy < 100 else ("Occipital Lobe" if cy > 145 else "Parieto-Temporal Region")
        loc_str = f"{hemisphere} {lobe}"
    else:
        loc_str = "Normal Symmetrical Parenchyma"

    raw_gray_uint8 = np.uint8(np.clip(raw_heatmap, 0.0, 1.0) * 255)

    return mode, {
        "is_tumor": is_tumor,
        "prediction_label": "TUMOR DETECTED" if is_tumor else "NO TUMOR",
        "confidence_percentage": round(float(conf_percentage), 1),
        "raw_probability": round(float(pred_score), 4),
        "latency_ms": latency_ms,
        "localization": loc_str,
        "focus": focus,
        "original_image_base64": encode_image_base64(img_resized_bgr),
        "heatmap_base64": encode_image_base64(colored_cam_bgr),
        "heatmap_gray_base64": encode_image_base64(raw_gray_uint8),
        "overlay_base64": encode_image_base64(overlay_bgr),
    }


@app.route("/")
def index():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>NeuroScan AI</h1><p>Please place index.html in the same directory.</p>", 404


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        image_bytes = None
        if "file" in request.files:
            image_bytes = request.files["file"].read()
        elif "image" in request.files:
            image_bytes = request.files["image"].read()
        elif request.is_json:
            data = request.get_json(silent=True) or {}
            b64_str = data.get("image", "")
            if "," in b64_str:
                b64_str = b64_str.split(",", 1)[1]
            if b64_str:
                image_bytes = base64.b64decode(b64_str)

        if not image_bytes:
            return jsonify({"status": "error", "message": "No valid image provided."}), 400

        threshold = float(request.args.get("threshold", 0.20))
        alpha = float(request.args.get("alpha", 0.40))
        colormap = request.args.get("colormap", "jet")

        _, img_resized_bgr, img_tensor = preprocess_image(image_bytes)
        mode, results = infer_and_generate_gradcam(
            img_resized_bgr, img_tensor, threshold=threshold, alpha=alpha, colormap=colormap
        )

        return jsonify({
            "status": "success",
            "mode": mode,
            "model_loaded": MODEL_LOADED,
            "architecture": "VGG16 Transfer Learning + Grad-CAM" if MODEL_LOADED else "Heuristic Demo",
            "target_layer": "block5_conv3",
            "results": results,
        })

    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "system": "NeuroScan Brain Tumor Detection System",
        "mode": "vgg16_gradcam" if MODEL_LOADED else "heuristic_demo",
        "model_loaded": MODEL_LOADED,
        "input_dimensions": [224, 224, 3],
        "target_layer": "block5_conv3",
    })


if __name__ == "__main__":
    load_inference_model()
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print("=" * 64)
    print("NeuroScan AI - Brain Tumor Detection Web Application")
    print(f"Serving at http://127.0.0.1:{port} (model_loaded={MODEL_LOADED})")
    print("=" * 64)
    app.run(host="0.0.0.0", port=port, debug=debug)
