from dotenv import load_dotenv
import copy
import os
import json
import random

load_dotenv()

SYSTEM_PROMPT = """You are a VFX planning assistant. Given a scene description and a creative prompt,
you output a JSON object describing the VFX layers to generate.

Always respond with ONLY valid JSON — no explanation, no markdown, no code fences.

Use this exact structure:
{
  "effect_type": "fog | smoke | haze | dust",
  "scene_context": "brief description of the scene",
  "layers": [
    {
      "name": "layer name",
      "density": 0.0 to 1.0,
      "color_rgb": [R, G, B],
      "opacity": 0.0 to 1.0,
      "height_falloff": 0.0 to 1.0,
      "wind_direction_degrees": 0 to 360,
      "blur_radius": 0 to 50
    }
  ]
}"""


_CEREBRAS_MODELS = [
    "meta-llama/Llama-3.3-70B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
]

def _llm_call(user_message: str) -> str:
    from huggingface_hub import InferenceClient

    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN not set. Add it to your .env file.")

    client = InferenceClient(provider="cerebras", api_key=hf_token)

    last_error = None
    for model in _CEREBRAS_MODELS:
        try:
            print(f"  [planner] Trying cerebras / {model}...")
            response = client.chat_completion(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_message},
                ],
                max_tokens=1024,
                temperature=0.3,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"  [planner] {model} failed: {e}")
            last_error = e

    raise RuntimeError(f"All Cerebras models failed. Last error: {last_error}")

_SHOT_CLOSE_KEYWORDS = {"face", "portrait", "close-up", "close up", "macro", "headshot", "detail"}
_SHOT_WIDE_KEYWORDS = {"landscape", "wide", "panorama", "horizon", "aerial", "overhead", "skyline", "field", "forest", "ocean", "mountain", "cityscape"}

def detect_shot_type(scene_description: str) -> str:
    desc = scene_description.lower()
    if any(k in desc for k in _SHOT_CLOSE_KEYWORDS):
        return "close-up"
    if any(k in desc for k in _SHOT_WIDE_KEYWORDS):
        return "wide"
    return "medium"

def sample_palette(image_path: str, n: int = 5) -> list:
    from PIL import Image as _Img
    img = _Img.open(image_path).convert("RGB").resize((150, 150))
    quantized = img.quantize(colors=n, method=_Img.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    return [[palette[i * 3], palette[i * 3 + 1], palette[i * 3 + 2]] for i in range(n)]

def plan_vfx(scene_description: str, creative_prompt: str,
             shot_type: str = "medium", palette_hint: list = None) -> dict:
    shot_hints = {
        "wide": "Wide shot — use broad expansive coverage, low height falloff, gentle density.",
        "medium": "Medium shot — balanced coverage and density.",
        "close-up": "Close-up shot — subtle fine-detail layers, tighter falloff, restrained density.",
    }
    shot_line = shot_hints.get(shot_type, shot_hints["medium"])
    palette_line = ""
    if palette_hint:
        palette_line = f"\nReference color palette (dominant RGB values): {palette_hint} — draw color inspiration from these."

    user_message = (
        f"Scene: {scene_description}\n"
        f"Shot type: {shot_type} — {shot_line}{palette_line}\n"
        f"Effect request: {creative_prompt}"
    )

    raw = _llm_call(user_message)
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    return json.loads(raw)

def generate_variations_from_plan(plan: dict, n_variations: int = 6) -> list:

    variations = []
    for i in range(n_variations):
        rng = random.Random(i * 137 + 3)          
        v = copy.deepcopy(plan)
        v["variation_index"] = i
        v["style_seed"] = i * 1000 + 42           

        for layer in v["layers"]:
            layer["density"] = round(
                max(0.1, min(1.0, layer["density"] + rng.uniform(-0.25, 0.25))), 2)
            layer["opacity"] = round(
                max(0.1, min(1.0, layer["opacity"] + rng.uniform(-0.20, 0.20))), 2)
            layer["color_rgb"] = [
                max(0, min(255, layer["color_rgb"][0] + rng.randint(-25, 25))),
                max(0, min(255, layer["color_rgb"][1] + rng.randint(-25, 25))),
                max(0, min(255, layer["color_rgb"][2] + rng.randint(-25, 25))),
            ]
            layer["wind_direction_degrees"] = (
                layer["wind_direction_degrees"] + rng.randint(-60, 60)) % 360
            layer["blur_radius"] = max(
                0, min(50, layer["blur_radius"] + rng.randint(-8, 8)))
            layer["height_falloff"] = round(
                max(0.0, min(1.0, layer["height_falloff"] + rng.uniform(-0.15, 0.15))), 2)

        variations.append(v)
    return variations

def save_plan(plan: dict, output_dir: str = "vfx_output"):
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "vfx_plan.json")

    with open(output_path, "w") as f:
        json.dump(plan, f, indent=2)

    print(f"Plan saved to {output_path}")
    return output_path

if __name__ == "__main__":
    result = plan_vfx(
        scene_description="A dense forest at dawn with sunlight filtering through the trees",
        creative_prompt="Add thick, low-lying morning fog rolling across the ground"
    )
    print(json.dumps(result, indent=2))
    save_plan(result)

