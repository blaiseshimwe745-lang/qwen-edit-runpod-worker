"""
RunPod Serverless worker for Qwen-Image-Edit-2511.

Image-to-image editing with text instructions.

Input:
{
  "input": {
    "image": "data:image/png;base64,... or https URL",
    "prompt": "edit instruction",
    "negative_prompt": "",
    "num_inference_steps": 30,
    "true_cfg_scale": 4.0,
    "seed": 12345
  }
}

Output:
{ "images": ["data:image/png;base64,..."], "seed_used": 12345 }
"""

import base64
import io
import os
import random
import sys
import traceback


def _say(msg):
    print(f"[boot] {msg}", flush=True)
    print(f"[boot] {msg}", file=sys.stderr, flush=True)


_say(f"Python: {sys.version}")
_say(f"Env MODEL_ID: {os.environ.get('MODEL_ID')}")

try:
    import torch
    _say(f"torch={torch.__version__} cuda={torch.cuda.is_available()} dev={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
except Exception as e:
    _say(f"FATAL torch: {e}")
    traceback.print_exc()
    raise

try:
    import diffusers
    _say(f"diffusers={diffusers.__version__}")
except Exception as e:
    _say(f"FATAL diffusers: {e}")
    raise

try:
    import runpod
    _say(f"runpod imported")
except Exception as e:
    _say(f"FATAL runpod: {e}")
    raise


MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen-Image-Edit-2511")
pipe = None
pipe_load_error = None


def _load():
    global pipe, pipe_load_error
    if pipe is not None or pipe_load_error is not None:
        return
    _say(f"Loading {MODEL_ID} ...")
    try:
        # Try the dedicated edit pipeline first.
        try:
            from diffusers import QwenImageEditPipeline as PipeClass
            _say("Using QwenImageEditPipeline")
        except Exception:
            from diffusers import DiffusionPipeline as PipeClass
            _say("Falling back to DiffusionPipeline")

        p = PipeClass.from_pretrained(
            MODEL_ID,
            torch_dtype=DTYPE,
        )
        p = p.to("cuda")
        try:
            p.set_progress_bar_config(disable=True)
        except Exception:
            pass
        pipe = p
        _say("Pipeline ready on CUDA.")
    except Exception as e:
        pipe_load_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2500:]}"
        _say(f"PIPELINE LOAD FAILED: {e}")
        print(pipe_load_error, file=sys.stderr, flush=True)


def _load_image(s):
    if not s:
        return None
    from PIL import Image
    if s.startswith("data:"):
        b64 = s.split(",", 1)[1]
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if s.startswith("http"):
        import urllib.request
        with urllib.request.urlopen(s, timeout=30) as r:
            return Image.open(io.BytesIO(r.read())).convert("RGB")
    return None


def _img_to_data(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def handler(event):
    try:
        if pipe is None:
            _load()
        if pipe_load_error:
            return {"error": "pipeline_load_failed", "detail": pipe_load_error[:3000]}

        inp = (event or {}).get("input", {}) or {}
        prompt = (inp.get("prompt") or "").strip()
        if not prompt:
            return {"error": "missing 'prompt'"}
        image = _load_image(inp.get("image"))
        if image is None:
            return {"error": "missing 'image' (data URL or https URL)"}

        negative_prompt = inp.get("negative_prompt") or None
        steps = int(inp.get("num_inference_steps", 30))
        cfg = float(inp.get("true_cfg_scale", 4.0))
        num_images = max(1, min(int(inp.get("num_images", 1)), 4))
        seed = inp.get("seed")
        if seed is None:
            seed = random.randint(0, 2**31 - 1)
        seed = int(seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)

        # Try a few common kwarg combos to handle pipeline API drift
        call_kwargs = dict(
            image=image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            num_images_per_prompt=num_images,
            generator=gen,
        )
        # true_cfg_scale is Qwen-specific; pipeline may accept guidance_scale instead
        try:
            result = pipe(true_cfg_scale=cfg, **call_kwargs)
        except TypeError:
            result = pipe(guidance_scale=cfg, **call_kwargs)

        images = [_img_to_data(im) for im in result.images]
        return {
            "images": images,
            "seed_used": seed,
            "model": MODEL_ID,
        }
    except Exception as e:
        return {
            "error": f"{type(e).__name__}: {e}",
            "trace": traceback.format_exc()[-2500:],
        }


try:
    _load()
except Exception as e:
    _say(f"pre-load wrapper caught: {e}")
    pipe_load_error = f"{e}\n{traceback.format_exc()}"

_say("Starting runpod.serverless.start...")
runpod.serverless.start({"handler": handler})
