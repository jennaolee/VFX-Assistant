import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from transformers import BlipProcessor, BlipForConditionalGeneration

from vfx_config import load_config
from vfx_planner import plan_vfx, save_plan, generate_variations_from_plan, detect_shot_type, sample_palette
from vfx_layer_generator import load_pipeline, layer_to_prompt, generate_layer, generate_layer_sequence
from vfx_compositor import composite_layer, estimate_depth_mask
from vfx_video import process_video, process_video_multi

load_dotenv()

def _preset_path(name: str, presets_dir: str) -> str:
    return os.path.join(os.path.expanduser(presets_dir), f"{name}.json")

def save_preset(plan: dict, name: str, presets_dir: str = "~/.vfx_presets"):
    path = _preset_path(name, presets_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"  Preset '{name}' saved → {path}")

def load_preset(name: str, presets_dir: str = "~/.vfx_presets") -> dict:
    path = _preset_path(name, presets_dir)
    if not os.path.exists(path):
        pdir = os.path.expanduser(presets_dir)
        available = [f[:-5] for f in os.listdir(pdir) if f.endswith(".json")] \
            if os.path.isdir(pdir) else []
        print(f"Error: preset '{name}' not found at {path}")
        if available:
            print(f"Available presets: {', '.join(sorted(available))}")
        sys.exit(1)
    with open(path) as f:
        plan = json.load(f)
    print(f"  Preset '{name}' loaded from {path}")
    return plan

# Parameter override helper for variation mode 
_KEY_ALIASES = {
    "density": "density",
    "d": "density",
    "opacity": "opacity",
    "op": "opacity",
    "blur": "blur_radius",
    "blur_radius": "blur_radius",
    "wind": "wind_direction_degrees",
    "wind_direction_degrees": "wind_direction_degrees",
    "falloff": "height_falloff",
    "height_falloff": "height_falloff",
}
_INT_PARAMS = {"blur_radius", "wind_direction_degrees"}

def apply_param_overrides(plan: dict, overrides: list) -> dict:
    """Apply --set key=value strings to every layer in the plan."""
    if not overrides:
        return plan
    for override in overrides:
        key, sep, val_str = override.partition("=")
        if not sep:
            print(f"  Warning: --set '{override}' ignored (expected key=value)")
            continue
        key = key.strip()
        full_key = _KEY_ALIASES.get(key)
        if not full_key:
            print(f"  Warning: --set unknown param '{key}', skipping")
            continue
        val = int(val_str) if full_key in _INT_PARAMS else float(val_str)
        for layer in plan["layers"]:
            layer[full_key] = val
        print(f"  Override applied: {full_key} = {val}")
    return plan

def extract_keyframes(video_path: str, n: int = 3) -> list:
    """Sample n evenly-spaced frames from the video."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    indices = [int(total * i / (n + 1)) for i in range(1, n + 1)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

    cap.release()
    print(f"  Extracted {len(frames)} keyframes from {total} total frames")
    return frames

def load_captioner():
    print("  Loading BLIP captioner...")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base", torch_dtype=torch.float32)
    return processor, model

def caption_frame(processor, model, frame: Image.Image) -> str:
    inputs = processor(frame.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=50)
    return processor.decode(out[0], skip_special_tokens=True)

def analyze_scene(frames: list) -> str:
    processor, model = load_captioner()
    captions = []
    for i, frame in enumerate(frames):
        caption = caption_frame(processor, model, frame)
        print(f"  Frame {i + 1}: {caption}")
        captions.append(caption)
    seen, unique = set(), []
    for c in captions:
        if c not in seen:
            seen.add(c)
            unique.append(c)
    return "; ".join(unique)

def make_contact_sheet(
    images: list,
    labels: list,
    output_path: str,
    thumb_w: int = 400,
    thumb_h: int = 300,
) -> str:
    n = len(images)
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)

    label_h = 28
    sheet_w = cols * thumb_w
    sheet_h = rows * (thumb_h + label_h)
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)

    for i, (img, label) in enumerate(zip(images, labels)):
        col = i % cols
        row = i // cols
        x   = col * thumb_w
        y   = row * (thumb_h + label_h)

        thumb = img.convert("RGB").resize((thumb_w, thumb_h), Image.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.rectangle([x, y, x + 36, y + 20], fill=(0, 0, 0, 180))
        draw.text((x + 4, y + 3),            f"v{i}",  fill=(255, 220, 60))
        draw.text((x + 4, y + thumb_h + 5),  label,    fill=(190, 190, 190))

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    sheet.save(output_path)
    print(f"  Contact sheet → {output_path}")
    return output_path

def run_variations(
    video_path: str,
    creative_prompt: str,
    n_variations: int,
    frames: list,
    scene_description: str,
    extra_negative: str = "",
    param_overrides: list = None,
    use_depth: bool = False,
    exr_output: bool = False,
    compare: bool = False,
    cfg: dict = None,
):
    cfg = cfg or {}
    n_variations = max(4, min(8, n_variations))
    shot_type = detect_shot_type(scene_description)
    print(f"\n[Variation mode]  {n_variations} candidates  |  shot type: {shot_type}\n")

    print("[2/3] Planning base VFX...")
    base_plan = plan_vfx(scene_description, creative_prompt, shot_type=shot_type)
    print(f"  Base effect : {base_plan['effect_type']}")
    print(f"  Base layers : {[l['name'] for l in base_plan['layers']]}\n")

    variations = generate_variations_from_plan(base_plan, n_variations)

    preview_frame = frames[len(frames) // 2]
    preview_secs  = cfg.get("preview_clip_seconds", 3)

    depth_mask_arr = None
    if use_depth:
        print("  Computing depth mask for preview frame...")
        depth_mask_arr = estimate_depth_mask(preview_frame,
                                             strength=cfg.get("depth_strength", 0.6))

    print("[3/3] Generating layers and compositing previews...\n")
    pipe = load_pipeline()

    preview_images = []
    preview_labels = []

    for v in variations:
        idx = v["variation_index"]
        seed = v["style_seed"]
        var_dir = os.path.join(cfg.get("output_dir", "vfx_output"), "variations", f"v{idx}")
        layers_dir = os.path.join(var_dir, "layers")

        print(f"--- Variation {idx}  (seed={seed}) ---")
        if param_overrides:
            apply_param_overrides(v, param_overrides)
        save_plan(v, output_dir=var_dir)

        for layer in v["layers"]:
            prompt, neg = layer_to_prompt(layer, v, extra_negative=extra_negative)
            generate_layer(pipe, prompt, neg, layer, output_dir=layers_dir,
                           num_samples=cfg.get("num_samples", 3), seed=seed)

        pil_frame = preview_frame.convert("RGBA").copy()
        for layer in v["layers"]:
            layer_path = os.path.join(layers_dir, f"{layer['name']}.png")
            if os.path.exists(layer_path):
                layer_img = Image.open(layer_path).convert("RGBA")
                pil_frame = composite_layer(pil_frame, layer_img, layer, v["effect_type"],
                                            depth_mask=depth_mask_arr)

        preview_images.append(pil_frame)

        first = v["layers"][0]
        preview_labels.append(
            f"d={first['density']:.2f}  op={first['opacity']:.2f}  "
            f"wind={first['wind_direction_degrees']}°  blur={first['blur_radius']}"
        )

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        cap.release()
        max_f = int(fps * preview_secs)
        depth_masks_dict = None
        if use_depth and depth_mask_arr is not None:
            depth_masks_dict = {layer["name"]: depth_mask_arr for layer in v["layers"]}

        process_video(
            video_path, v,
            layers_dir=layers_dir,
            output_dir=var_dir,
            max_frames=max_f,
            temporal=True,
            exr_output=exr_output,
            compare=compare,
            depth_masks=depth_masks_dict,
            cfg=cfg,
        )
        print()

    out_dir = cfg.get("output_dir", "vfx_output")
    sheet_path = os.path.join(out_dir, "variations_contact_sheet.png")
    make_contact_sheet(
        preview_images, preview_labels, output_path=sheet_path,
        thumb_w=cfg.get("thumb_w", 400), thumb_h=cfg.get("thumb_h", 300),
    )

    print("\n=== Variation mode complete ===")
    print(f"Contact sheet   → {sheet_path}")
    print(f"Variation dirs  → {out_dir}/variations/v0 … v{n_variations - 1}/")
    print()

    try:
        choice = input(
            f"Enter variation number [0–{n_variations - 1}] to render full video "
            f"(or press Enter to skip): "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        choice = ""

    if choice.isdigit() and 0 <= int(choice) < n_variations:
        chosen = int(choice)
        chosen_v = variations[chosen]
        chosen_dir = os.path.join(out_dir, "variations", f"v{chosen}", "layers")

        depth_masks_dict = None
        if use_depth and depth_mask_arr is not None:
            depth_masks_dict = {layer["name"]: depth_mask_arr for layer in chosen_v["layers"]}

        print(f"\n[Rendering full video with variation {chosen}...]")
        process_video(
            video_path, chosen_v,
            layers_dir=chosen_dir,
            output_dir=out_dir,
            temporal=True,
            exr_output=exr_output,
            compare=compare,
            depth_masks=depth_masks_dict,
            cfg=cfg,
        )
    else:
        print(f"  Skipped. Run later with:")
        print(f'    python main.py {video_path} "{creative_prompt}" --use-variation <N>')
    print()

def run(
    video_path: str,
    creative_prompt: str,
    use_variation: int = None,
    load_preset_name: str = None,
    save_preset_name: str = None,
    param_overrides: list = None,
    extra_negative: str = "",
    reference_path: str = None,
    use_depth: bool = False,
    exr_output: bool = False,
    compare: bool = False,
    effects: list = None,
    n_temporal_frames: int = None,
    cfg: dict = None,
):
    cfg = cfg or {}
    out_dir = cfg.get("output_dir", "vfx_output")
    presets_dir = cfg.get("presets_dir", "~/.vfx_presets")

    print("\n=== VFX Assistant ===\n")

    if use_variation is not None:
        var_dir = os.path.join(out_dir, "variations", f"v{use_variation}")
        plan_path = os.path.join(var_dir, "vfx_plan.json")
        layers_dir = os.path.join(var_dir, "layers")

        if not os.path.exists(plan_path):
            print(f"Error: variation {use_variation} not found at {plan_path}")
            print("Run with --variations first.")
            sys.exit(1)

        with open(plan_path) as f:
            plan = json.load(f)

        print(f"[Using saved variation {use_variation}]")
        print(f"  Effect: {plan['effect_type']}  |  seed={plan.get('style_seed', 'n/a')}")
        print(f"  Layers: {[l['name'] for l in plan['layers']]}\n")

        if param_overrides:
            apply_param_overrides(plan, param_overrides)

        depth_masks = _build_depth_masks(video_path, plan, use_depth, cfg)

        print("[1/1] Compositing onto video...")
        process_video(video_path, plan, layers_dir=layers_dir, output_dir=out_dir,
                      temporal=True, exr_output=exr_output, compare=compare,
                      depth_masks=depth_masks, cfg=cfg)
        return

    if effects and len(effects) > 1:
        print("[1/4] Analyzing scene...")
        frames = extract_keyframes(video_path)
        scene_description = analyze_scene(frames)
        shot_type = detect_shot_type(scene_description)
        palette_hint = sample_palette(reference_path) if reference_path else None
        print(f"  Scene: {scene_description}\n")

        plans = []
        layers_dirs = []
        pipe = None

        for effect in effects:
            print(f"[Planning effect: {effect}]")
            p = plan_vfx(scene_description, f"{creative_prompt} ({effect})",
                         shot_type=shot_type, palette_hint=palette_hint)
            p["effect_type"] = effect
            if param_overrides:
                apply_param_overrides(p, param_overrides)
            effect_dir = os.path.join(out_dir, "effects", effect)
            save_plan(p, output_dir=effect_dir)
            plans.append(p)
            layers_dirs.append(os.path.join(effect_dir, "layers"))

        if pipe is None:
            pipe = load_pipeline()

        for plan, ldir in zip(plans, layers_dirs):
            for layer in plan["layers"]:
                prompt, neg = layer_to_prompt(layer, plan, extra_negative=extra_negative)
                generate_layer(pipe, prompt, neg, layer, output_dir=ldir,
                               num_samples=cfg.get("num_samples", 3))

        print("[Compositing multi-effect video...]")
        process_video_multi(video_path, plans, layers_dirs, output_dir=out_dir,
                            temporal=True, exr_output=exr_output, compare=compare, cfg=cfg)
        print(f"\n=== Done ===\n")
        return

    print("[1/4] Analyzing scene...")
    frames = extract_keyframes(video_path)
    scene_description = analyze_scene(frames)
    shot_type = detect_shot_type(scene_description)
    palette_hint = sample_palette(reference_path) if reference_path else None
    print(f"  Scene: {scene_description}  |  Shot type: {shot_type}\n")

    print("[2/4] Planning VFX layers...")
    if load_preset_name:
        plan = load_preset(load_preset_name, presets_dir)
    else:
        plan = plan_vfx(scene_description, creative_prompt,
                        shot_type=shot_type, palette_hint=palette_hint)

    if param_overrides:
        apply_param_overrides(plan, param_overrides)

    if save_preset_name:
        save_preset(plan, save_preset_name, presets_dir)

    save_plan(plan, output_dir=out_dir)
    print(f"  Effect type : {plan['effect_type']}  |  Shot type: {shot_type}")
    print(f"  Layers ({len(plan['layers'])}):")
    for layer in plan["layers"]:
        print(f"    - {layer['name']}  density={layer['density']}  opacity={layer['opacity']}")
    print()

    print("[3/4] Generating VFX layers...")
    pipe = load_pipeline()
    layers_dir = os.path.join(out_dir, "layers")
    if n_temporal_frames and n_temporal_frames > 1:
        print(f"  Temporal sequence mode: {n_temporal_frames} keyframes per layer")
        for layer in plan["layers"]:
            prompt, neg = layer_to_prompt(layer, plan, extra_negative=extra_negative)
            generate_layer_sequence(pipe, prompt, neg, layer, output_dir=layers_dir,
                                    n_keyframes=n_temporal_frames)
    else:
        for layer in plan["layers"]:
            prompt, neg = layer_to_prompt(layer, plan, extra_negative=extra_negative)
            generate_layer(pipe, prompt, neg, layer, output_dir=layers_dir,
                           num_samples=cfg.get("num_samples", 3))
    print()

    print("[4/4] Compositing onto video...")
    depth_masks = _build_depth_masks(video_path, plan, use_depth, cfg)
    process_video(video_path, plan, layers_dir=layers_dir, output_dir=out_dir,
                  temporal=True, exr_output=exr_output, compare=compare,
                  depth_masks=depth_masks, cfg=cfg)

    print(f"\n=== Done ===\n")


def _build_depth_masks(video_path: str, plan: dict, use_depth: bool, cfg: dict) -> dict | None:
    """Compute depth masks for all layers from the first video frame (if requested)."""
    if not use_depth:
        return None
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    first_frame = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    print("  Computing depth mask from first frame...")
    mask = estimate_depth_mask(first_frame, strength=cfg.get("depth_strength", 0.6))
    return {layer["name"]: mask for layer in plan["layers"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="VFX Assistant — guided atmospheric VFX pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py clip.mp4 "Add thick morning fog"
  python main.py clip.mp4 "Add fog" --variations 6
  python main.py clip.mp4 "Add fog" --use-variation 3
  python main.py clip.mp4 "Add fog" --effects fog,smoke
  python main.py clip.mp4 "Add fog" --reference mood.png
  python main.py clip.mp4 "Add fog" --set density=0.8 --set blur=12
  python main.py clip.mp4 "Add fog" --save-preset dawn_fog
  python main.py clip.mp4 "anything" --load-preset dawn_fog
  python main.py clip.mp4 "Add fog" --negative "people, cars"
  python main.py clip.mp4 "Add fog" --exr --compare --depth
        """,
    )
    parser.add_argument("video_path", help="Input video file path")

    parser.add_argument("creative_prompt", help="Creative effect description")

    parser.add_argument("--variations", metavar="N", type=int, default=None,
                        help="Generate N variation previews (4–8) + contact sheet")
    
    parser.add_argument("--use-variation", metavar="N", type=int, default=None,
                        dest="use_variation",
                        help="Composite a previously generated variation N onto the full video")

    parser.add_argument("--effects", metavar="TYPE[,TYPE...]", default=None,
                        help="Stack multiple effect types, e.g. fog,smoke")

    parser.add_argument("--reference", metavar="IMAGE", default=None,
                        help="Reference image — dominant colours guide layer colour choices")
    
    parser.add_argument("--negative",  metavar="WORDS", default="",
                        help="Extra words appended to the diffusion negative prompt")

    parser.add_argument("--set", metavar="KEY=VALUE", action="append", default=[],
                        dest="set_params",
                        help="Override a layer parameter for all layers (repeatable)")

    parser.add_argument("--save-preset", metavar="NAME", default=None, dest="save_preset",
                        help="Save the final plan as a named preset in ~/.vfx_presets/")
    
    parser.add_argument("--load-preset", metavar="NAME", default=None, dest="load_preset",
                        help="Skip LLM planning — load this named preset instead")

    parser.add_argument("--exr", action="store_true",
                        help="Also write 16-bit TIFF frame sequence (compositing-ready)")
    
    parser.add_argument("--compare", action="store_true",
                        help="Output side-by-side original vs composited video")
    
    parser.add_argument("--depth", action="store_true",
                        help="Use MiDaS depth estimation to mask VFX behind foreground objects")

    parser.add_argument("--temporal-frames", metavar="N", type=int, default=None,
                        dest="temporal_frames",
                        help="Generate N keyframe images per layer and cross-fade between them "
                             "for frame-by-frame moving VFX (e.g. 8 or 16). "
                             "Omit or set to 1 for the default single-image drift mode.")

    args = parser.parse_args()

    if args.variations is not None and args.use_variation is not None:
        print("Error: --variations and --use-variation are mutually exclusive.")
        sys.exit(1)

    cfg = load_config()

    if args.variations is not None:
        print("\n=== VFX Assistant [Variation Mode] ===\n")
        print("[1/3] Analyzing scene...")
        frames = extract_keyframes(args.video_path)
        scene_description = analyze_scene(frames)
        print(f"  Scene: {scene_description}\n")

        run_variations(
            video_path=args.video_path,
            creative_prompt=args.creative_prompt,
            n_variations=args.variations,
            frames=frames,
            scene_description=scene_description,
            extra_negative=args.negative,
            param_overrides=args.set_params,
            use_depth=args.depth,
            exr_output=args.exr,
            compare=args.compare,
            cfg=cfg,
        )
    else:
        run(
            video_path=args.video_path,
            creative_prompt=args.creative_prompt,
            use_variation=args.use_variation,
            load_preset_name=args.load_preset,
            save_preset_name=args.save_preset,
            param_overrides=args.set_params,
            extra_negative=args.negative,
            reference_path=args.reference,
            use_depth=args.depth,
            exr_output=args.exr,
            compare=args.compare,
            effects=args.effects.split(",") if args.effects else None,
            n_temporal_frames=args.temporal_frames,
            cfg=cfg,
        )
