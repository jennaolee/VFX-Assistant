import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import math
import colorsys
import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageFilter, ImageChops
import torch
from diffusers import DiffusionPipeline

load_dotenv()

def load_plan(plan_path: str = "vfx_output/vfx_plan.json") -> dict:
    with open(plan_path, "r") as f:
        return json.load(f)

def layer_to_prompt(layer: dict, plan: dict, extra_negative: str = "") -> tuple[str, str]:
    r, g, b = layer["color_rgb"]
    density_desc = "thick, dense" if layer["density"] > 0.6 else "light, wispy"
    wind_desc = f"drifting at {layer['wind_direction_degrees']} degrees"

    prompt = (
        f"{density_desc} {plan['effect_type']}, {layer['name']}, "
        f"RGB color ({r}, {g}, {b}), volumetric, atmospheric, "
        f"{wind_desc}, {plan['scene_context']}, "
        f"isolated VFX layer, transparent background, no ground, no sky, "
        f"cinematic, photorealistic, 4K"
    )

    negative = (
        "landscape, ground, terrain, buildings, people, animals, "
        "solid background, sharp edges, colorful, oversaturated"
    )

    if extra_negative:
        negative += f", {extra_negative}"

    return prompt, negative

def load_pipeline() -> DiffusionPipeline:
    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.bfloat16
    else:
        device, dtype = "cpu", torch.float32

    models = [
        "sd2-community/stable-diffusion-2-1", 
        "runwayml/stable-diffusion-v1-5",  
    ]

    token = os.getenv("HF_TOKEN")
    for model_id in models:
        try:
            print(f"Loading diffusion model: {model_id} on {device}...")
            pipe = DiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                token=token,
                safety_checker=None,
                requires_safety_checker=False
            )
            pipe = pipe.to(device)
            pipe.enable_attention_slicing()
            pipe._vfx_model_id = model_id
            return pipe
        except Exception as e:
            print(f"  Could not load {model_id}: {e}")
            print("  Trying next model...")

    raise RuntimeError("No diffusion model could be loaded.")

def _rgb_to_hsv_arr(arr: np.ndarray) -> np.ndarray:
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    Cmax = arr.max(axis=-1)
    Cmin = arr.min(axis=-1)
    delta = Cmax - Cmin

    h = np.zeros(Cmax.shape, dtype=np.float32)
    s = np.where(Cmax > 0, delta / (Cmax + 1e-10), 0.0).astype(np.float32)
    v = Cmax

    mr = (Cmax == r) & (delta > 0)
    mg = (Cmax == g) & (delta > 0)
    mb = (Cmax == b) & (delta > 0)
    h[mr] = ((g[mr] - b[mr]) / (delta[mr] + 1e-10)) % 6
    h[mg] = (b[mg] - r[mg]) / (delta[mg] + 1e-10) + 2
    h[mb] = (r[mb] - g[mb]) / (delta[mb] + 1e-10) + 4
    h /= 6.0

    return np.stack([h, s, v], axis=-1)

def _hsv_to_rgb_arr(arr: np.ndarray) -> np.ndarray:
    h, s, v = arr[..., 0], arr[..., 1], arr[..., 2]
    i = (h * 6).astype(int)
    f = h * 6 - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i = i % 6

    out = np.zeros(arr.shape, dtype=np.float32)
    for k, (rv, gv, bv) in enumerate([(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]):
        m = i == k
        out[m, 0] = rv[m]
        out[m, 1] = gv[m]
        out[m, 2] = bv[m]
    return out

def extract_alpha_from_luminance(image: Image.Image) -> Image.Image:
    rgb = image.convert("RGB")
    lum = np.array(rgb.convert("L"), dtype=np.float32) / 255.0
    alpha = np.power(lum, 0.7)
    alpha_img = Image.fromarray((alpha * 255).astype(np.uint8), mode="L")
    r, g, b = rgb.split()
    return Image.merge("RGBA", (r, g, b, alpha_img))

def apply_layer_parameters(image: Image.Image, layer: dict) -> Image.Image:
    r, g, b, a = image.split()
    rgb_arr = np.array(Image.merge("RGB", (r, g, b)), dtype=np.float32) / 255.0

    tr, tg, tb = [x / 255.0 for x in layer["color_rgb"]]
    target_h, target_s, _ = colorsys.rgb_to_hsv(tr, tg, tb)

    hsv = _rgb_to_hsv_arr(rgb_arr)
    hsv[..., 0] = target_h                             
    hsv[..., 1] = hsv[..., 1] * 0.3 + target_s * 0.7  
    rgb_arr = _hsv_to_rgb_arr(hsv)

    tinted = Image.fromarray((rgb_arr * 255).clip(0, 255).astype(np.uint8), mode="RGB")
    r, g, b = tinted.split()
    image = Image.merge("RGBA", (r, g, b, a))

    blur_radius = layer.get("blur_radius", 0)
    if blur_radius > 0:
        r, g, b, a = image.split()
        rgb = Image.merge("RGB", (r, g, b)).filter(ImageFilter.GaussianBlur(radius=blur_radius))
        a = a.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        r, g, b = rgb.split()
        image = Image.merge("RGBA", (r, g, b, a))

    height_falloff = layer.get("height_falloff", 0)
    if height_falloff > 0:
        width, height = image.size
        fade_pixels = int(height * height_falloff)
        gradient = np.ones((height, width), dtype=np.float32)
        if fade_pixels > 0:
            t = np.linspace(0.0, 1.0, fade_pixels)
            smooth = t * t * (3 - 2 * t)  # smoothstep: ease-in/ease-out
            gradient[:fade_pixels, :] = smooth[:, np.newaxis]
        gradient_img = Image.fromarray((gradient * 255).astype(np.uint8), mode="L")
        r, g, b, a = image.split()
        a = ImageChops.multiply(a, gradient_img)
        image = Image.merge("RGBA", (r, g, b, a))

    wind_degrees = layer.get("wind_direction_degrees", 0)
    if wind_degrees != 0:
        arr = np.array(image, dtype=np.float32)
        accumulated = np.zeros_like(arr)
        angle_rad = math.radians(wind_degrees)
        strength = 15
        half = strength // 2
        for i in range(-half, half + 1):
            sx = int(round(i * math.cos(angle_rad)))
            sy = int(round(i * math.sin(angle_rad)))
            accumulated += np.roll(np.roll(arr, sy, axis=0), sx, axis=1)
        image = Image.fromarray((accumulated / strength).clip(0, 255).astype(np.uint8), mode="RGBA")

    return image


def generate_layer_sequence(pipe, prompt: str, negative_prompt: str, layer: dict,
                            output_dir: str, n_keyframes: int, seed: int = None) -> list:
    
    os.makedirs(output_dir, exist_ok=True)
    res = 768 if getattr(pipe, "_vfx_model_id", "").startswith("stabilityai") else 512
    base_seed = seed if seed is not None else int(torch.randint(0, 2 ** 31, (1,)).item())

    seq_paths = [os.path.join(output_dir, f"{layer['name']}_{k:04d}.png") for k in range(n_keyframes)]
    if all(os.path.exists(p) for p in seq_paths):
        print(f"  Checkpoint found — loading '{layer['name']}' sequence ({n_keyframes} frames)")
        return [Image.open(p).convert("RGBA") for p in seq_paths]

    print(f"Generating layer sequence: {layer['name']} "
          f"({n_keyframes} keyframes, base_seed={base_seed})")

    images = []
    for k in range(n_keyframes):
        if os.path.exists(seq_paths[k]):
            print(f"  Frame {k}: checkpoint, loading")
            images.append(Image.open(seq_paths[k]).convert("RGBA"))
            continue

        frame_seed = base_seed + k * 137
        generator = torch.Generator(device=pipe.device).manual_seed(frame_seed)

        print(f"  Frame {k + 1}/{n_keyframes}  (seed={frame_seed})...")
        raw = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=50,
            guidance_scale=12.0,
            width=res,
            height=res,
            generator=generator,
        ).images[0]

        rgba = extract_alpha_from_luminance(raw)
        image = apply_layer_parameters(rgba, layer)

        r, g, b, a = image.split()
        a = a.point(lambda x: int(x * layer["opacity"]))
        image = Image.merge("RGBA", (r, g, b, a))

        image.save(seq_paths[k])
        images.append(image)

    print(f"  Saved {n_keyframes}-frame sequence for '{layer['name']}'")
    return images


def generate_layer(pipe, prompt: str, negative_prompt: str, layer: dict, output_dir: str,
                   num_samples: int = 3, seed: int = None) -> str:

    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{layer['name']}.png")
    if os.path.exists(output_path):
        print(f"  Checkpoint found — skipping '{layer['name']}' (delete to regenerate)")
        return output_path

    print(f"Generating layer: {layer['name']} ({num_samples} samples)"
          + (f"  [seed={seed}]" if seed is not None else ""))

    best_image = None
    best_score = -1

    for i in range(num_samples):
        print(f"  Sample {i + 1}/{num_samples}...")
        res = 768 if getattr(pipe, "_vfx_model_id", "").startswith("stabilityai/stable-diffusion-2") else 512

        generator = None
        if seed is not None:
            generator = torch.Generator(device=pipe.device).manual_seed(seed + i)

        raw = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=50,
            guidance_scale=12.0,
            width=res,
            height=res,
            generator=generator,
        ).images[0]

        rgba = extract_alpha_from_luminance(raw)
        score = float(np.array(rgba.split()[3]).var())
        print(f"    Texture score: {score:.1f}")

        if score > best_score:
            best_score = score
            best_image = rgba

    image = apply_layer_parameters(best_image, layer)

    r, g, b, a = image.split()
    a = a.point(lambda x: int(x * layer["opacity"]))
    image = Image.merge("RGBA", (r, g, b, a))

    image.save(output_path)
    print(f"  Saved to {output_path}")
    return output_path

if __name__ == "__main__":
    plan = load_plan()
    pipe = load_pipeline()

    output_dir = "vfx_output/layers"
    generated = []

    for layer in plan["layers"]:
        prompt, negative_prompt = layer_to_prompt(layer, plan)
        path = generate_layer(pipe, prompt, negative_prompt, layer, output_dir)
        generated.append({"layer": layer["name"], "path": path})

    print("\n--- Generation Complete ---")
    for g in generated:
        print(f"  {g['layer']} → {g['path']}")
