import os
import sys
import json
import numpy as np
from PIL import Image
import torch


def load_plan(plan_path: str = "vfx_output/vfx_plan.json") -> dict:
    with open(plan_path, "r") as f:
        return json.load(f)

def load_layers(plan: dict, layers_dir: str = "vfx_output/layers") -> list:
    """Load each layer PNG alongside its spec from the plan."""
    loaded = []
    for layer in plan["layers"]:
        path = os.path.join(layers_dir, f"{layer['name']}.png")
        if not os.path.exists(path):
            print(f"  Warning: layer '{layer['name']}' not found at {path}, skipping")
            continue
        loaded.append((layer, Image.open(path).convert("RGBA")))
    return loaded

def load_layers_sequences(plan: dict, layers_dir: str = "vfx_output/layers") -> list:
    loaded = []
    for layer in plan["layers"]:
        seq_imgs = []
        k = 0
        while True:
            seq_path = os.path.join(layers_dir, f"{layer['name']}_{k:04d}.png")
            if os.path.exists(seq_path):
                seq_imgs.append(Image.open(seq_path).convert("RGBA"))
                k += 1
            else:
                break

        if seq_imgs:
            print(f"  Layer '{layer['name']}': {len(seq_imgs)}-frame sequence")
            loaded.append((layer, seq_imgs))
        else:
            single_path = os.path.join(layers_dir, f"{layer['name']}.png")
            if not os.path.exists(single_path):
                print(f"  Warning: layer '{layer['name']}' not found at {single_path}, skipping")
                continue
            loaded.append((layer, [Image.open(single_path).convert("RGBA")]))
    return loaded

def _screen(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    return 1.0 - (1.0 - base) * (1.0 - layer)

def _overlay(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    low = 2.0 * base * layer
    high = 1.0 - 2.0 * (1.0 - base) * (1.0 - layer)
    return np.where(base < 0.5, low, high)

def _normal(base: np.ndarray, layer: np.ndarray) -> np.ndarray:
    return layer

BLEND_MODES = {
    "fog": _screen,
    "haze": _screen,
    "mist":_screen,
    "smoke": _overlay,
    "dust": _overlay,
}


_depth_model_cache: dict = {}

def load_depth_model():
    """Load Intel DPT-Hybrid-MiDaS for monocular depth estimation (cached)."""
    if "model" not in _depth_model_cache:
        from transformers import pipeline as _hf_pipeline
        print("  Loading depth model (Intel/dpt-hybrid-midas)...")
        _depth_model_cache["model"] = _hf_pipeline(
            "depth-estimation",
            model="Intel/dpt-hybrid-midas",
            device=0 if torch.cuda.is_available() else -1,
        )
    return _depth_model_cache["model"]

def estimate_depth_mask(frame: Image.Image, strength: float = 0.6) -> np.ndarray:
    estimator = load_depth_model()
    result = estimator(frame.convert("RGB"))
    depth_pil = result["depth"]                           
    depth_arr = np.array(depth_pil, dtype=np.float32)

    depth_min, depth_max = depth_arr.min(), depth_arr.max()
    if depth_max > depth_min:
        depth_arr = (depth_arr - depth_min) / (depth_max - depth_min)
    else:
        depth_arr = np.ones_like(depth_arr)

    mask = 1.0 - strength * (1.0 - depth_arr)
    return mask.astype(np.float32)

def composite_layer(base: Image.Image, layer_img: Image.Image, layer_spec: dict,
                    effect_type: str, depth_mask: np.ndarray = None) -> Image.Image:

    if layer_img.size != base.size:
        layer_img = layer_img.resize(base.size, Image.LANCZOS)

    base_arr = np.array(base, dtype=np.float32) / 255.0
    layer_arr = np.array(layer_img, dtype=np.float32) / 255.0

    base_rgb = base_arr[..., :3]
    layer_rgb = layer_arr[..., :3]
    layer_alpha = layer_arr[..., 3:4]

    if depth_mask is not None:
        dm = depth_mask
        if dm.shape[:2] != (base.size[1], base.size[0]):
            dm_img = Image.fromarray((dm * 255).astype(np.uint8), mode="L")
            dm_img = dm_img.resize(base.size, Image.LANCZOS)
            dm = np.array(dm_img, dtype=np.float32) / 255.0
        layer_alpha = layer_alpha * dm[..., np.newaxis]

    blend_fn = BLEND_MODES.get(effect_type.lower(), _normal)
    blended = blend_fn(base_rgb, layer_rgb)

    result_rgb = layer_alpha * blended + (1.0 - layer_alpha) * base_rgb
    result_rgb = result_rgb.clip(0, 1)

    base_alpha = base_arr[..., 3:4]
    result = np.concatenate([result_rgb, base_alpha], axis=-1)

    return Image.fromarray((result * 255).astype(np.uint8), mode="RGBA")

def composite(base_path: str | None, plan: dict, layers_dir: str = "vfx_output/layers") -> Image.Image:
    if base_path and os.path.exists(base_path):
        base = Image.open(base_path).convert("RGBA")
        print(f"Base: {base_path}  ({base.size[0]}x{base.size[1]})")
    else:
        print("No base image provided — using dark placeholder")
        base = Image.new("RGBA", (768, 768), (20, 20, 30, 255))

    layers = load_layers(plan, layers_dir)
    if not layers:
        print("No layers found — nothing to composite.")
        return base

    blend_label = BLEND_MODES.get(plan["effect_type"].lower(), _normal).__name__.lstrip("_")
    print(f"Effect: {plan['effect_type']}  →  blend mode: {blend_label}")
    print(f"Compositing {len(layers)} layer(s)...")

    for layer_spec, layer_img in layers:
        print(f"  + {layer_spec['name']}  (opacity {layer_spec['opacity']})")
        base = composite_layer(base, layer_img, layer_spec, plan["effect_type"])

    return base

def save_composite(image: Image.Image, output_dir: str = "vfx_output") -> str:
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "composite.png")
    image.save(output_path)
    print(f"Composite saved → {output_path}")
    return output_path

if __name__ == "__main__":
    base_path = sys.argv[1] if len(sys.argv) > 1 else None
    plan = load_plan()
    result = composite(base_path, plan)
    save_composite(result)
