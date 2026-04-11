import os
import yaml

DEFAULTS: dict = {
    "num_samples": 3,           
    "num_inference_steps": 50,
    "guidance_scale": 12.0,
    "n_variations": 6,
    "output_dir": "vfx_output",
    "presets_dir": "~/.vfx_presets",
    "thumb_w": 400,
    "thumb_h": 300,
    "preview_clip_seconds": 3,
    "wind_scroll_speed": 0.4,   
    "flicker_amplitude": 0.04,  
    "flicker_frequency": 0.08, 
    "depth_strength": 0.6,      
    "exr_output": False,
}

def load_config(path: str = "vfx_config.yaml") -> dict:
    cfg = dict(DEFAULTS)
    if os.path.exists(path):
        with open(path) as f:
            overrides = yaml.safe_load(f) or {}
        unknown = [k for k in overrides if k not in DEFAULTS]
        if unknown:
            print(f"  [config] Unknown key(s) in {path}: {unknown}")
        cfg.update({k: v for k, v in overrides.items() if k in DEFAULTS})
        print(f"  Config loaded from {path}")
    return cfg
