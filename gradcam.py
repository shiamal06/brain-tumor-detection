"""
Gradient-weighted Class Activation Mapping (Grad-CAM) Module

- Target layer: block5_conv3 (final convolutional layer of VGG16)
- Computes gradients via tf.GradientTape
- Global average pooling of gradients -> channel importance weights
- ReLU activation on weighted sum, normalized to [0, 1]
- Supports JET, HOT, and TURBO OpenCV colormaps
- Default overlay blend: 60% original MRI + 40% heatmap
"""

import cv2
import numpy as np
import tensorflow as tf


COLORMAP_MAP = {
    "jet": cv2.COLORMAP_JET,
    "hot": cv2.COLORMAP_HOT,
    "turbo": cv2.COLORMAP_TURBO,
}


def _find_nested_vgg_backbone(model, last_conv_layer_name):
    """Finds a nested backbone containing last_conv_layer_name, if any."""
    try:
        target = model.get_layer(last_conv_layer_name)
        return None, target
    except ValueError:
        for idx, layer in enumerate(model.layers):
            if hasattr(layer, "get_layer"):
                try:
                    target = layer.get_layer(last_conv_layer_name)
                    return (idx, layer), target
                except ValueError:
                    continue
    raise ValueError(f"Could not locate target layer '{last_conv_layer_name}' in model.")


def get_gradcam_heatmap(model, img_array, last_conv_layer_name="block5_conv3", pred_index=None):
    """
    Computes a normalized Grad-CAM heatmap for an input MRI tensor.

    Works for both flat VGG16 models and models with a nested VGG16 Functional
    backbone (compatible with TensorFlow 2.12+ and Keras 3).
    """
    img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
    nested_info, target_layer = _find_nested_vgg_backbone(model, last_conv_layer_name)

    if nested_info is None:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[target_layer.output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_tensor, training=False)
            class_channel = predictions[:, 0] if pred_index is None else predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)
    else:
        backbone_idx, backbone = nested_info
        conv_model = tf.keras.models.Model(
            inputs=backbone.inputs,
            outputs=[target_layer.output, backbone.output],
        )
        head_layers = model.layers[backbone_idx + 1 :]

        with tf.GradientTape() as tape:
            conv_outputs, backbone_out = conv_model(img_tensor, training=False)
            x = backbone_out
            for layer in head_layers:
                x = layer(x, training=False)
            predictions = x
            class_channel = predictions[:, 0] if pred_index is None else predictions[:, pred_index]
        grads = tape.gradient(class_channel, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0.0)

    max_val = tf.math.reduce_max(heatmap)
    heatmap = heatmap / max_val if max_val > 0 else tf.zeros_like(heatmap)

    heatmap_resized = cv2.resize(
        heatmap.numpy().astype(np.float32),
        (224, 224),
        interpolation=cv2.INTER_LINEAR,
    )
    prediction_score = float(predictions[0][0])
    return np.clip(heatmap_resized, 0.0, 1.0), prediction_score


def generate_gradcam_overlay(original_bgr_224, heatmap, alpha=0.40, colormap="jet", threshold=0.20):
    """
    Applies a threshold and colormap to the Grad-CAM heatmap and blends it onto
    the resized MRI image (default: 60% MRI + 40% heatmap).
    """
    threshold = float(np.clip(threshold, 0.0, 0.95))
    alpha = float(np.clip(alpha, 0.0, 1.0))

    thresh_map = np.where(heatmap >= threshold, (heatmap - threshold) / (1.0 - threshold), 0.0)
    thresh_map = np.clip(thresh_map, 0.0, 1.0)
    heatmap_uint8 = np.uint8(255 * thresh_map)

    cv_cmap = COLORMAP_MAP.get(str(colormap).lower(), cv2.COLORMAP_JET)
    colored_heatmap_bgr = cv2.applyColorMap(heatmap_uint8, cv_cmap)

    active_mask = (thresh_map > 0)[..., np.newaxis]
    beta = 1.0 - alpha
    blended = cv2.addWeighted(original_bgr_224, beta, colored_heatmap_bgr, alpha, 0)
    superimposed_bgr = np.where(active_mask, blended, original_bgr_224).astype(np.uint8)

    return colored_heatmap_bgr, superimposed_bgr, thresh_map


def locate_tumor_focus(heatmap, threshold=0.40):
    """Calculates centroid, bounding box, and approximate area % of the peak region."""
    binary_mask = (heatmap >= threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest_contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(largest_contour)
    if moments["m00"] != 0:
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
    else:
        cx, cy = 112, 112

    x, y, w, h = cv2.boundingRect(largest_contour)
    area_px = cv2.contourArea(largest_contour)
    cranium_area_approx = np.pi * 85 * 95
    area_percent = min(100.0, (area_px / cranium_area_approx) * 100.0)

    return {
        "centroid": (cx, cy),
        "bounding_box": (x, y, w, h),
        "area_percent": round(area_percent, 2),
    }
