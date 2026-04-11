import os
import sys
import subprocess
import shutil
import math
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from vfx_compositor import load_plan, load_layers, load_layers_sequences, composite_layer

def get_video_info(video_path: str) -> dict:
    cap = cv2.VideoCapture(video_path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "total": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


def has_audio(video_path: str) -> bool:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", video_path],
        capture_output=True, text=True
    )
    return "audio" in result.stdout

def mux_audio(video_no_audio: str, original_video: str, output_path: str):
    cmd = [
        "ffmpeg", "-y",
        "-i", video_no_audio,
        "-i", original_video,
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  Warning: audio mux failed — saving without audio.\n  {result.stderr.strip()}")
        shutil.copy(video_no_audio, output_path)

def _get_interpolated_layer(imgs: list, frame_idx: int, total_frames: int) -> Image.Image:
    n = len(imgs)
    if n == 1:
        return imgs[0]
    t = frame_idx / max(total_frames - 1, 1)
    pos = t * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    alpha = pos - lo
    if lo == hi or alpha < 1e-6:
        return imgs[lo]
    arr_lo = np.array(imgs[lo], dtype=np.float32)
    arr_hi = np.array(imgs[hi], dtype=np.float32)
    blended = arr_lo * (1.0 - alpha) + arr_hi * alpha
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8), mode="RGBA")


def _drift_layer(layer_img: Image.Image, layer_spec: dict, frame_idx: int,
                 scroll_speed: float, flicker_amp: float, flicker_freq: float) -> Image.Image:
    
    wind_rad = math.radians(layer_spec.get("wind_direction_degrees", 0))
    density = layer_spec.get("density", 0.5)
    speed = density * scroll_speed

    dx = int(round(frame_idx * speed * math.cos(wind_rad)))
    dy = int(round(frame_idx * speed * math.sin(wind_rad)))

    arr = np.array(layer_img)
    if dy != 0:
        arr = np.roll(arr, dy % arr.shape[0], axis=0)
    if dx != 0:
        arr = np.roll(arr, dx % arr.shape[1], axis=1)

    if flicker_amp > 0:
        flicker = 1.0 + flicker_amp * math.sin(frame_idx * flicker_freq)
        flicker = max(0.0, min(1.0, flicker))
        arr[..., 3] = np.clip(arr[..., 3].astype(np.float32) * flicker, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode="RGBA")

def create_comparison_frame(original: Image.Image, composited: Image.Image) -> Image.Image:
    w, h = original.size
    out = Image.new("RGB", (w * 2 + 2, h), (80, 80, 80))
    out.paste(original.convert("RGB"),   (0,     0))
    out.paste(composited.convert("RGB"), (w + 2, 0))
    return out

def process_video(
    video_path: str,
    plan: dict,
    layers_dir: str = "vfx_output/layers",
    output_dir: str = "vfx_output",
    max_frames: int = None,
    temporal: bool = True,
    scroll_speed: float = 0.4,
    flicker_amp: float = 0.04,
    flicker_freq: float = 0.08,
    depth_masks: dict = None,
    exr_output: bool = False,
    compare: bool = False,
    cfg: dict = None,
) -> str:

    if cfg:
        scroll_speed = cfg.get("wind_scroll_speed", scroll_speed)
        flicker_amp = cfg.get("flicker_amplitude", flicker_amp)
        flicker_freq = cfg.get("flicker_frequency", flicker_freq)

    layers = load_layers_sequences(plan, layers_dir)
    if not layers:
        raise RuntimeError("No layers found. Run vfx_layer_generator.py first.")

    effect_type = plan["effect_type"]
    info = get_video_info(video_path)
    fps, width, height, total = info["fps"], info["width"], info["height"], info["total"]
    n_frames = min(total, max_frames) if max_frames else total

    print(f"Input : {video_path}")
    print(f"Frames: {n_frames}/{total}  |  FPS: {fps:.2f}  |  Size: {width}x{height}")
    print(f"Effect: {effect_type}  |  Layers: {[l['name'] for l, _ in layers]}")
    if compare:
        print("  Mode: side-by-side comparison")

    os.makedirs(output_dir, exist_ok=True)
    temp_path = os.path.join(output_dir, "_temp_no_audio.mp4")
    output_path = os.path.join(output_dir, "output.mp4")
    out_w = (width * 2 + 2) if compare else width

    if exr_output:
        tiff_dir = os.path.join(output_dir, "frames_tiff")
        os.makedirs(tiff_dir, exist_ok=True)
        print(f"  EXR/TIFF frames → {tiff_dir}/")

    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(
        temp_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (out_w, height),
    )

    print("Compositing frames...")
    frame_idx = 0

    with tqdm(total=n_frames, unit="frame", dynamic_ncols=True) as pbar:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            original_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pil_frame = original_pil.convert("RGBA")

            for layer_spec, layer_imgs in layers:
                img = _get_interpolated_layer(layer_imgs, frame_idx, n_frames)
                if temporal:
                    img = _drift_layer(img, 
                                       layer_spec, 
                                       frame_idx,
                                       scroll_speed, 
                                       flicker_amp, 
                                       flicker_freq)
                depth_mask = (depth_masks or {}).get(layer_spec["name"])
                pil_frame = composite_layer(pil_frame, 
                                            img, 
                                            layer_spec, 
                                            effect_type,
                                            depth_mask=depth_mask)

            if exr_output:
                arr16 = np.array(pil_frame.convert("RGB")).astype(np.uint16) * 257
                tiff_img = Image.fromarray(arr16.astype(np.uint16), mode="RGB")
                tiff_img.save(os.path.join(tiff_dir, f"frame_{frame_idx:05d}.tiff"))

            if compare:
                out_pil = create_comparison_frame(original_pil, pil_frame)
            else:
                out_pil = pil_frame

            bgr = cv2.cvtColor(np.array(out_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            writer.write(bgr)

            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()

    if has_audio(video_path) and not exr_output:
        print("Muxing audio...")
        mux_audio(temp_path, video_path, output_path)
        os.remove(temp_path)
    else:
        shutil.move(temp_path, output_path)

    print(f"\nDone → {output_path}")
    return output_path

def process_video_multi(
    video_path: str,
    plans: list,
    layers_dirs: list,
    output_dir: str = "vfx_output",
    **kwargs,
) -> str:
    from vfx_compositor import load_layers_sequences as _ll

    all_layers: list[tuple] = []
    for plan, ldir in zip(plans, layers_dirs):
        layers = _ll(plan, ldir)
        for spec, imgs in layers:
            spec["_effect_type"] = plan["effect_type"]
        all_layers.extend(layers)

    if not all_layers:
        raise RuntimeError("No layers found across any effect plan.")

    merged_plan = dict(plans[0])
    merged_plan["layers"] = [spec for spec, _ in all_layers]

    scroll_speed = kwargs.get("scroll_speed", 0.4)
    flicker_amp = kwargs.get("flicker_amp", 0.04)
    flicker_freq = kwargs.get("flicker_freq", 0.08)
    temporal = kwargs.get("temporal", True)
    exr_output = kwargs.get("exr_output", False)
    compare = kwargs.get("compare", False)
    max_frames = kwargs.get("max_frames", None)
    cfg = kwargs.get("cfg", None)
    if cfg:
        scroll_speed = cfg.get("wind_scroll_speed", scroll_speed)
        flicker_amp = cfg.get("flicker_amplitude", flicker_amp)
        flicker_freq = cfg.get("flicker_frequency", flicker_freq)

    info = get_video_info(video_path)
    fps, width, height, total = info["fps"], info["width"], info["height"], info["total"]
    n_frames = min(total, max_frames) if max_frames else total
    out_w = (width * 2 + 2) if compare else width

    os.makedirs(output_dir, exist_ok=True)
    temp_path = os.path.join(output_dir, "_temp_multi_no_audio.mp4")
    output_path = os.path.join(output_dir, "output_multi.mp4")
    if exr_output:
        tiff_dir = os.path.join(output_dir, "frames_tiff_multi")
        os.makedirs(tiff_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(temp_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, height))

    print(f"Multi-effect compositing ({len(plans)} effects, {n_frames} frames)...")
    frame_idx = 0
    with tqdm(total=n_frames, unit="frame", dynamic_ncols=True) as pbar:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            original_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pil_frame = original_pil.convert("RGBA")

            for layer_spec, layer_imgs in all_layers:
                effect_type = layer_spec.get("_effect_type", plans[0]["effect_type"])
                img = _get_interpolated_layer(layer_imgs, frame_idx, n_frames)
                if temporal:
                    img = _drift_layer(img, layer_spec, frame_idx, scroll_speed, flicker_amp, flicker_freq)
                pil_frame = composite_layer(pil_frame, img, layer_spec, effect_type)

            if exr_output:
                arr16 = np.array(pil_frame.convert("RGB")).astype(np.uint16) * 257
                Image.fromarray(arr16.astype(np.uint16), mode="RGB").save(
                    os.path.join(tiff_dir, f"frame_{frame_idx:05d}.tiff"))

            out_pil = create_comparison_frame(original_pil, pil_frame) if compare else pil_frame
            bgr = cv2.cvtColor(np.array(out_pil.convert("RGB")), cv2.COLOR_RGB2BGR)
            writer.write(bgr)

            frame_idx += 1
            pbar.update(1)

    cap.release()
    writer.release()

    if has_audio(video_path) and not exr_output:
        mux_audio(temp_path, video_path, output_path)
        os.remove(temp_path)
    else:
        shutil.move(temp_path, output_path)

    print(f"\nDone → {output_path}")
    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vfx_video.py <input_video.mp4>")
        sys.exit(1)

    plan = load_plan()
    process_video(sys.argv[1], plan)
