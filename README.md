# VFX Assistant
### IAT460: Generative AI
**Simon Fraser University, Spring 2026**
**Jenna Lee**

---

VFX Assistant is an end-to-end AI-driven pipeline that automatically generates and composites atmospheric visual effects onto video footage from a natural language description.

---

## Table of Contents

1. [Concept and Ideation](#1-concept-and-ideation)
2. [AI Techniques](#2-ai-techniques)
3. [Features](#3-features)
4. [System Architecture](#4-system-architecture)
5. [Setup Instructions](#5-setup-instructions)
6. [Usage](#6-usage)
7. [Sample Outputs](#7-sample-outputs)
8. [Development Process](#8-development-process)
9. [File Structure](#9-file-structure)
10. [Known Limitations](#10-known-limitations)

---

## 1. Concept and Ideation

### The Problem

Adding atmospheric VFX to video requires professional compositing software, knowledge of blend modes and alpha channels, and substantial time. For independent filmmakers and students this barrier is extremely restricting.

### The Solution

VFX Assistant allows users to input a video and natural language creative prompt and automatically manages the technical translation, from scene analysis to layer parameters to composited video.

### Design Decisions

Several deliberate design choices shaped the system:

- **Language as the interface.** A natural language prompt is expressive and accessible to a broad range of users. The LLM acts as an interpreter between creative intent and technical parameters.
- **Parametric planning over direct generation.** Rather than generating a final composite directly, the system plans a set of parametric layers first. This makes the output inspectable, editable, and reproducible.
- **Temporal coherend.** Two temporal modes: a lightweight drift system and a full keyframe sequence are used to enhance realism.
- **Depth awareness.** Monocular depth estimation was integrated to keep effects physically grounded behind foreground objects.
- **Exploration over commitment.** Variation mode lets users generate and compare multiple aesthetic directions before rendering the full video.

---

## 2. AI Techniques

VFX Assistant integrates five distinct AI/ML components, each chosen for a specific role in the pipeline:

| Stage | Model | Role |
|---|---|---|
| Scene understanding | BLIP (`Salesforce/blip-image-captioning-base`) | Captions sampled keyframes to produce a scene description |
| Effect planning | Llama 3.3-70B via Cerebras (HuggingFace) | Translates scene and prompt into structured JSON layer parameters |
| Layer generation | Stable Diffusion 2.1 / 1.5 (HuggingFace Diffusers) | Generates RGBA atmospheric texture images from prompts |
| Depth estimation | DPT-Hybrid-MiDaS (`Intel/dpt-hybrid-midas`) | Estimates per-pixel depth to mask VFX behind foreground objects |
| Alpha extraction | Luminance-based gamma curve | Derives soft alpha channels from generated images without hard matting |

### Reasoning

- **BLIP** grounds the planning stage in the actual content of the scene rather than relying on user description alone, improving the physical realism of generated effects.
- **LLM planning** encodes domain knowledge about atmospheric effects in a way that generalizes across scene types without requiring direct user knowledge.
- **Stable Diffusion** produces textures with the soft, volumetric characteristics that atmospheric effects require.
- **MiDaS** enables depth-aware compositing from a single frame with no scene geometry metadata, making it practical for arbitrary footage.
- **Best-of-3 sampling** with alpha variance scoring selects the most texturally detailed generation from multiple candidates, compensating for the stochastic variability of diffusion.

---

## 3. Features

CLI arguments are provided in ()
1. **Automated scene analysis** — BLIP captions sampled keyframes; rule-based shot type classification (wide / medium / close-up) informs planning
2. **LLM-driven VFX planning** — Llama 3.3-70B generates a parametric layer plan as structured JSON from scene and prompt input
3. **Stable Diffusion layer generation** — best-of-3 sampling with alpha variance scoring; luminance-based alpha extraction
4. **Post-processing pipeline** — HSV colour tinting, Gaussian blur, smoothstep height falloff, directional wind motion blur
5. **Temporal drift** — per-frame wind scroll and sine-wave opacity flicker applied to a single generated image
6. **Temporal sequence mode** — generates N keyframe images per layer and cross-fades between them frame-by-frame (`--temporal-frames N`)
7. **Depth-aware compositing** — MiDaS depth mask attenuates VFX opacity on near-foreground objects (`--depth`)
8. **Variation explorer** — generates 4–8 distinct plan variants, renders preview clips, and produces a contact sheet (`--variations N`)
9. **Interactive variation picker** — select a variation from the contact sheet to render the full video
10. **Multi-effect stacking** — layer multiple independent effect types in sequence (`--effects fog,smoke`)
11. **Reference image colour guidance** — dominant palette extracted from a reference image biases layer colours (`--reference image.png`)
12. **Parameter overrides** — override any layer parameter at runtime (`--set density=0.8`)
13. **Named preset system** — save and reload VFX plans by name (`--save-preset`, `--load-preset`)
14. **16-bit TIFF export** — writes a linear frame sequence for downstream compositing (`--exr`)
15. **Side-by-side comparison video** — outputs original and composited frames side-by-side (`--compare`)
16. **Graphical user interface** — full GUI with video thumbnail preview, live log output, and all pipeline options (`python vfx_gui.py`)

---

## 4. System Architecture
<img src="assets/system-design.png" alt="Description" width="250">

```
Input: video and creative prompt

1. Scene Analysis:
- BLIP captions 3 keyframes --> scene description and shot type

2. VFX Planning:
- Llama 3.3-70B --> JSON layer plan

3. Layer Generation 
- Stable Diffusion --> RGBA textures
- Best-of-3 sampling
- Post-processing pipeline

4. Video Compositing
- Frame-by-frame: blend mode + temporal motion
- Optional: depth masking, comparison, TIFF export

Output: output.mp4
```

---

## 5. Setup Instructions

### Requirements

- Python 3.11+
- FFmpeg installed and on PATH (`brew install ffmpeg` on macOS)
- ~10 GB disk space for model downloads (first run only)
- GPU recommended (CUDA or Apple MPS); CPU works but is significantly slower

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd VFX-Assistant

# 2. Create and activate a conda environment
conda create -n vfx-assistant python=3.11 -y
conda activate vfx-assistant

# 3. Install dependencies
pip install -r requirements.txt

or 
pip install torch torchvision
pip install diffusers transformers accelerate 
pip install huggingface_hub pillow opencv-python tdqm
pip install python-dotenv pyyaml   
```

### API Key

Create a `.env` file in the project root:

```
HF_TOKEN=your_huggingface_token_here
```

A free account is sufficient.

### First Run

Model weights (~5–8 GB) are downloaded automatically from HuggingFace Hub on first run and cached in `~/.cache/huggingface/`. Subsequent runs load from cache.

---

## 6. Usage

### Graphical Interface (recommended)

```bash
python vfx_gui.py
```

- Click the video preview area or **Browse…** to select a video file
- Type a creative prompt
- Choose a mode, toggle options, and click **Run VFX Pipeline**
- Live output streams into the log panel on the right

### Command Line

```bash
# Basic run
python main.py clip.mp4 "<insert-creative-prompt>"

# With temporal sequence (8 keyframes per layer)
python main.py clip.mp4 "<insert-creative-prompt>" --temporal-frames 8

# Generate variations and pick the best look
python main.py clip.mp4 "<insert-creative-prompt>" --variations 3

# Stack multiple effects (separate effects with comma)
python main.py clip.mp4 "<insert-creative-prompt>e" --effects fog,smoke

# Depth-aware compositing and comparison output
python main.py clip.mp4 "<insert-creative-prompt>" --depth --compare

# Override layer parameters
python main.py clip.mp4 "<insert-creative-prompt>" --set density=0.9 --set blur=12

# Save and reuse a plan
python main.py clip.mp4 "<insert-creative-prompt>" --save-preset dawn_fog
python main.py clip.mp4 "<insert-creative-prompt>" --load-preset dawn_fog

# Reference image colour guidance + TIFF export
python main.py clip.mp4 "<insert-creative-prompt>" --reference mood.png --exr

# Negative prompt
python main.py clip.mp4 "<insert-creative-prompt>" --negative "people, cars"
```

### Output

All outputs are written to `vfx_output/` by default:

```
vfx_output/
├── output.mp4              // composited video
├── vfx_plan.json           // generated layer plan
├── layers/
│   ├── fog.png             // generated VFX layer(s)
│   └── fog_0000.png        // temporal sequence frames (if --temporal-frames used)
│   └── fog_0001.png
├── frames_tiff/            // 16-bit TIFF frames (if --exr used)
└── variations/             // variation previews (if --variations used)
    ├── variations_contact_sheet.png
    ├── v0/
    └── v1/ ...
```

---

## 7. Sample Outputs

### Fog - Variation Mode, N = 3
**Prompt:** `"Add light smoke in the sky and rolling on the ground"`

| Original | Composited V0 | Composited V1 | Composited V2 | Composited V3 |
|---|---|
| *<video src="data/beach.mp4" width="400" controls></video>* | *<video src="samples/variations/v0/output.mp4" width="250" controls></video>* | *<video src="samples/variations/v1/output.mp4" width="250" controls></video>* | *<video src="samples/variations/v2/output.mp4" width="250" controls></video>* | *<video src="samples/variations/v3/output.mp4" width="250" controls></video>* |

**Contact Sheet:**
<img src="samples/variations_contact_sheet.png" alt="Description" width="250">

**Generated plan: Composited V0**
```json
{
  "effect_type": "smoke",
  "scene_context": "A wide shot of a beach with clear blue water and a mountain in the background, with a fire on the beach.",
  "layers": [
    {
      "name": "Smoke Layer 1",
      "density": 0.67,
      "color_rgb": [
        126,
        141,
        133
      ],
      "opacity": 0.92,
      "height_falloff": 0.23,
      "wind_direction_degrees": 290,
      "blur_radius": 14
    },
    {
      "name": "Smoke Layer 2",
      "density": 0.9,
      "color_rgb": [
        202,
        181,
        179
      ],
      "opacity": 0.79,
      "height_falloff": 0.11,
      "wind_direction_degrees": 301,
      "blur_radius": 22
    },
    {
      "name": "Smoke Layer 3",
      "density": 0.52,
      "color_rgb": [
        239,
        244,
        255
      ],
      "opacity": 0.66,
      "height_falloff": 0.02,
      "wind_direction_degrees": 229,
      "blur_radius": 18
    }
  ],
  "variation_index": 0,
  "style_seed": 42
}
```

### Temporal Sequence — Frame Comparison
**Prompt:** `"Light smoke and fog over the forest"` with `--temporal-frames 8`

*<video src="samples/output_multi.mp4" width="400" controls></video>*

---

## 8. Development Process

### Ideation

The project began from a personal interest in visual effects and fluid simulation. The scope was refined toward atmospheric effects specifically because they are valuable for production contexts, visually forgiving of imperfection, and well-suited to diffusion model generation.

### Iteration 1 — Single Image Composite

The first working version generated a single Stable Diffusion image and composited it statically over every frame. This confirmed the basic pipeline but immediately revealed the core problem that a frozen effect looks artificial in practice.

### Iteration 2 — Temporal Drift

The second iteration introduced wind scroll and sine-wave opacity flicker. This produced an improvement in realism for short clips but became visually repetitive over longer footage due to the periodic texture tiling.

### Iteration 3 — LLM Planning

Early versions used hard-coded layer parameters. Replacing this with an LLM planning stage allowed the system to adapt its output to the scene content and prompt, and made multi-layer effects straightforward. The challenge was producing consistently structured JSON from the model, which I addressed through strict schema specification in the system prompt and post-processing to strip markdown artefacts.

### Iteration 4 — Depth Awareness

Fog and smoke floating in front of objects was a visually unrealistic failure mode of the early pipeline. Integrating MiDaS depth estimation to generate a foreground suppression mask addressed this directly and produced a improvements in perceived realism on scenes with clear foreground subjects.

### Iteration 5 — Temporal Sequence Mode

The limitation of drift mode on long clips motivated the keyframe sequence mode, in which the system generates N independent images per layer and cross-fading between them. The prime-step seed offset strategy was chosen after testing revealed that adjacent integer seeds produce correlated outputs, while prime-step offsets produce perceptually independent frames.

### Iteration 6 — GUI

The command-line interface was sufficient for development but inconsistent with the accessibility goals of the project. The GUI was built as a final iteration to make the full pipeline available to users unfamiliar with terminal operation, with a live log panel designed to maintain transparency about what the pipeline is doing at each stage.

### Tools and Process

- Development environment: VS Code
- Version control: Git
- Models: HuggingFace Hub model cards and Diffusers documentation

---

## 9. File Structure

```
VFX-Assistant/
├── main.py                 --> CLI entry point and pipeline orchestration
├── vfx_gui.py              --> GUI entry point
├── vfx_planner.py          --> LLM-based VFX planning (Llama via Cerebras)
├── vfx_layer_generator.py  --> Stable Diffusion layer generation
├── vfx_compositor.py       --> Blend modes, depth masking, compositing
├── vfx_video.py            --> Frame-by-frame video processing
├── vfx_config.py           --> Configuration loader
├── vfx_config.yaml         --> User-editable configuration
├── .env                    --> API keys (not committed, users must created their own .env file)
├── .gitignore
└── vfx_output/             --> Generated outputs 
```

---

## 10. Known Limitations

- **Depth mask is static** — computed from the first frame only, making it inaccurate on scenes with significant camera or subject motion
- **Texture tiling** — wind scroll is periodic which is visible over long clips
- **English-only planning** — the LLM and diffusion model text encoder perform best with English prompts, making the system unstable for other languages
- **Inference speed** — a full run with Stable Diffusion takes several minutes on CPU
- **Effect range** — currently limited to fog and smoke
- **Audio preservation** — requires FFmpeg and  omits audio if FFmpeg is not installed
