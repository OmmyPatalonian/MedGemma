#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, time, argparse, inspect
from typing import Optional, Dict, Any, Tuple

import numpy as np
from PIL import Image

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoProcessor
from peft import PeftModel

# Optional training helpers (CSV -> PIL)
try:
    from Retraining.Retraining import load_table, df_for_split, pil_from_row, coalesce_id, resolve_annot_path
except Exception:
    load_table = df_for_split = pil_from_row = coalesce_id = resolve_annot_path = None  # type: ignore

# Safety toggles
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

SYSTEM_TXT = "You are a radiologist writing a concise CT abdomen report. Bright/hyperattenuating foci in the kidneys usually represent stones."
CUDA_AVAILABLE = torch.cuda.is_available()
GPU_DEVICE = "cuda" if CUDA_AVAILABLE else "cpu"


class _DynamoOff:
    def __enter__(self):
        try:
            import torch._dynamo as dynamo
            self._ctx = dynamo.disable()
            self._ctx.__enter__()
        except Exception:
            self._ctx = None
        return self
    def __exit__(self, et, ev, tb):
        if self._ctx is not None:
            try:
                self._ctx.__exit__(et, ev, tb)
            except Exception:
                pass


def _str_to_dtype(dt: str):
    dt = (dt or "float32").lower()
    return {"float16": torch.float16, "bfloat16": torch.bfloat16}.get(dt, torch.float32)


def _long_short_resize(pil: Image.Image, target_long: int) -> Image.Image:
    if target_long <= 0:
        return pil
    w, h = pil.size
    long = max(w, h)
    if long <= target_long:
        return pil
    s = target_long / float(long)
    return pil.resize((int(round(w * s)), int(round(h * s))), Image.BILINEAR)


# ----------------------- Input selection -----------------------

def _pil_from_cli_args(args: argparse.Namespace) -> Image.Image:
    if args.image:
        if not os.path.isfile(args.image):
            raise FileNotFoundError(f"--image not found: {args.image}")
        return Image.open(args.image).convert("RGB")

    if args.csv is None:
        raise ValueError("Provide either --image OR (--csv with --study-id / --row-index).")

    if resolve_annot_path is None or load_table is None or pil_from_row is None:
        raise RuntimeError("Need Retraining.Retraining to build image from CSV.")

    csv_path = resolve_annot_path(args.csv)
    df_all = load_table(csv_path)
    df = df_for_split(df_all, args.split) if args.split else df_all

    row = None
    if args.study_id is not None:
        sid = str(args.study_id).strip()
        try:
            cand = df[(df.get("study_id", "").astype(str) == sid) |
                      (df.get("study_id_prefix", "").astype(str) == sid)]
        except Exception:
            cand = df.iloc[0:0]
        if len(cand) == 0:
            for _, rr in df.iterrows():
                try:
                    if coalesce_id(rr) == sid:
                        row = rr
                        break
                except Exception:
                    continue
        else:
            row = cand.iloc[0]
    elif args.row_index is not None:
        if args.row_index < 0 or args.row_index >= len(df):
            raise IndexError(f"--row-index {args.row_index} out of range (0..{len(df)-1})")
        row = df.iloc[args.row_index]
    else:
        raise ValueError("When using --csv, specify either --study-id or --row-index.")

    if row is None:
        raise RuntimeError("Could not resolve a row from CSV with the given selector.")

    return pil_from_row(row)


# ----------------------- Model/Processor -----------------------

def load_model_and_processor(base_path: str, adapter_path: Optional[str], dtype_str: str) -> Tuple[Any, Any]:
    torch_dtype = _str_to_dtype(dtype_str)
    model = AutoModelForCausalLM.from_pretrained(
        base_path, local_files_only=True, torch_dtype=torch_dtype, low_cpu_mem_usage=True, trust_remote_code=True
    )
    proc = AutoProcessor.from_pretrained(base_path, local_files_only=True, trust_remote_code=True)

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    if getattr(proc, "tokenizer", None) and getattr(proc.tokenizer, "pad_token_id", None) is None:
        eos_id = getattr(proc.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            proc.tokenizer.pad_token_id = eos_id

    model.to(GPU_DEVICE)
    return model, proc


# ----------------------- Chat builders -----------------------

def _build_msgs(pil_img: Image.Image):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_TXT}]},
        {"role": "user", "content": [
            {"type": "text", "text":
                "Please analyze the renal CT slice and reply with exactly these lines:\n"
                "Stone detected: Yes or No\n"
                "Stone location: <location or none>\n"
                "SizeY (mm): <integer>\n"
                "Hydronephrosis: yes or no\n"
                "No extra text."},
            {"type": "image", "image": pil_img}
        ]}
    ]


def _build_msgs_for_target(pil_img: Image.Image, target_kind: str):
    user_text = (
        "Please analyze the renal CT slice and reply with exactly these lines:\n"
        "Stone detected: Yes or No\n"
        "Stone location: <location or none>\n"
        "SizeY (mm): <integer>\n"
        "Hydronephrosis: yes or no\n"
        "No extra text."
    )
    tk = (target_kind or "").lower()
    if tk == "stone":
        prefill = "Stone detected: "
    elif tk == "left_right":
        prefill = "Stone detected: Yes\nStone location: "
    elif tk == "size":
        prefill = "Stone detected: Yes\nStone location: left\nSizeY (mm): "
    elif tk == "hydro":
        prefill = "Stone detected: Yes\nStone location: left\nSizeY (mm): 5\nHydronephrosis: "
    else:
        prefill = ""
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_TXT}]},
        {"role": "user", "content": [{"type": "text", "text": user_text}, {"type": "image", "image": pil_img}]},
        {"role": "assistant", "content": [{"type": "text", "text": prefill}]}
    ]


# ----------------------- Encoding helpers -----------------------

def _merge_to_device(enc: Dict[str, torch.Tensor], device: str) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in enc.items()}


def _filter_for_forward(model, enc: Dict[str, torch.Tensor], proc=None) -> Dict[str, torch.Tensor]:
    """
    STRICT filter for generate()/forward():
      - keep 'input_ids' always if present
      - keep 'attention_mask' only if forward accepts it
      - keep EXACTLY ONE vision tensor that forward() wants: 'images' OR 'pixel_values'
      - drop everything else (e.g., 'num_crops', 'pixel_mask', etc.)
      - remap between 'images' <-> 'pixel_values' as needed
    """
    allowed = set(inspect.signature(model.forward).parameters.keys())
    out: Dict[str, torch.Tensor] = {}

    # text
    if "input_ids" in enc:
        out["input_ids"] = enc["input_ids"]
    if "attention_mask" in enc and "attention_mask" in allowed:
        out["attention_mask"] = enc["attention_mask"]

    # vision
    has_images = "images" in enc
    has_pixels = "pixel_values" in enc
    wants_images = "images" in allowed
    wants_pixels = "pixel_values" in allowed

    if wants_images:
        if has_images:
            out["images"] = enc["images"]
        elif has_pixels:
            out["images"] = enc["pixel_values"]  # remap
    elif wants_pixels:
        if has_pixels:
            out["pixel_values"] = enc["pixel_values"]
        elif has_images:
            out["pixel_values"] = enc["images"]  # remap

    return out


def _detect_vision_key(enc: Dict[str, torch.Tensor], proc) -> str:
    # Prefer common names; fall back to any 4D float tensor
    for k in ("pixel_values", "images", "image", "vision_inputs", "inputs_vision"):
        if k in enc and torch.is_tensor(enc[k]):
            return k
    for k, v in enc.items():
        if torch.is_tensor(v) and v.ndim == 4 and v.dtype.is_floating_point:
            return k
    raise KeyError(f"No vision tensor key found in enc. Keys: {list(enc.keys())}")


def _encode_for_generate(proc, msgs, pil_img: Image.Image, device: str) -> Dict[str, torch.Tensor]:
    input_ids = proc.tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt")
    img_enc = proc.image_processor([pil_img], return_tensors="pt")
    enc = {"input_ids": input_ids, **img_enc}
    return _merge_to_device(enc, device)


def _encode_for_grad(proc, msgs, pil_img: Image.Image, device: str) -> Dict[str, torch.Tensor]:
    input_ids = proc.tokenizer.apply_chat_template(msgs, add_generation_prompt=False, tokenize=True, return_tensors="pt")
    img_enc = proc.image_processor([pil_img], return_tensors="pt")
    enc = {"input_ids": input_ids, **img_enc}
    return _merge_to_device(enc, device)


def _pil_from_model_input(proc, enc) -> Image.Image:
    vkey = _detect_vision_key(enc, proc)
    pv = enc[vkey].detach().cpu()[0]
    if hasattr(proc, "image_processor"):
        ip = proc.image_processor
        mean = getattr(ip, "image_mean", None)
        std = getattr(ip, "image_std", None)
        if mean is not None and std is not None:
            mean = torch.tensor(mean)[:, None, None]
            std = torch.tensor(std)[:, None, None]
            pv = pv * std + mean
    pv = pv.clamp(0, 1)
    arr = (pv.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ----------------------- Generation -----------------------

def generate_text(model, proc, pil_img, max_new_tokens=150) -> str:
    msgs = _build_msgs(pil_img)
    enc = _encode_for_generate(proc, msgs, pil_img, GPU_DEVICE)
    enc = _filter_for_forward(model, enc, proc)
    input_len = enc["input_ids"].shape[-1]
    with torch.no_grad():
        with _DynamoOff():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(proc.tokenizer, "eos_token_id", 0),
            )
    return proc.tokenizer.decode(out[0][input_len:], skip_special_tokens=True)


# ----------------------- Attribution -----------------------

def _forward_logits(model, enc):
    output = model(**enc)
    logits = getattr(output, "logits", None)
    if logits is None:
        raise RuntimeError("Model forward did not return logits.")
    return logits


def _saliency_map(abs_grad: torch.Tensor) -> torch.Tensor:
    g = abs_grad.detach().mean(dim=1)[0]
    g = g - g.min()
    return g / (g.max() - g.min()).clamp(min=1e-8)


def plt_colormap(gray_01: np.ndarray) -> np.ndarray:
    x = np.clip(gray_01, 0.0, 1.0)
    r = np.clip(4 * x - 1.5, 0, 1)
    g = np.clip(4 * x - 0.5, 0, 1)
    b = np.clip(-4 * x + 2.5, 0, 1)
    return np.stack([r, g, b], axis=-1)


def _overlay_heatmap(rgb: Image.Image, heatmap: np.ndarray, alpha: float = 0.35) -> Image.Image:
    heatmap_rgb = (plt_colormap(heatmap) * 255).astype(np.uint8)
    hm_img = Image.fromarray(heatmap_rgb, mode="RGB").convert("RGBA")
    base = rgb.convert("RGBA")
    hm_img.putalpha(int(alpha * 255))
    return Image.alpha_composite(base, hm_img).convert("RGB")


def _first_id(proc, text_variants):
    for t in text_variants:
        ids = proc.tokenizer.encode(t, add_special_tokens=False)
        if ids:
            return ids[0]
    raise RuntimeError(f"Could not tokenize any of: {text_variants}")


def make_target_fn(proc, target_kind: str):
    target_kind = target_kind.lower()
    if target_kind == "stone":
        YES = _first_id(proc, [" Yes", "Yes"]); NO = _first_id(proc, [" No", "No"])
        return lambda logits: logits[0, logits.shape[1]-1, YES] - logits[0, logits.shape[1]-1, NO]
    if target_kind == "hydro":
        YES = _first_id(proc, [" yes", "yes"]); NO = _first_id(proc, [" no", "no"])
        return lambda logits: logits[0, logits.shape[1]-1, YES] - logits[0, logits.shape[1]-1, NO]
    if target_kind == "left_right":
        LEFT = _first_id(proc, [" Left", "Left", " left", "left"])
        RIGHT = _first_id(proc, [" Right", "Right", " right", "right"])
        return lambda logits: logits[0, logits.shape[1]-1, LEFT] - logits[0, logits.shape[1]-1, RIGHT]
    if target_kind == "size":
        DIG = [_first_id(proc, [f" {d}", str(d)]) for d in "0123456789"]
        return lambda logits: logits[0, logits.shape[1]-1, DIG].logsumexp(dim=0)
    raise ValueError(f"Unknown --target {target_kind}")


def compute_saliency(model, proc, pil_img: Image.Image, *, device: str = "cpu",
                     ig_steps: int = 12, mode: str = "both",
                     target_kind: str = "stone", downsample_long: int = 0) -> Dict[str, Any]:
    pil_for_proc = _long_short_resize(pil_img, downsample_long) if downsample_long > 0 else pil_img
    msgs = _build_msgs_for_target(pil_for_proc, target_kind)
    enc = _encode_for_grad(proc, msgs, pil_for_proc, device=device)
    enc = _filter_for_forward(model, enc, proc)

    vkey = _detect_vision_key(enc, proc)
    if torch.is_tensor(enc[vkey]):
        enc[vkey].requires_grad_(True)

    model_input_pil = _pil_from_model_input(proc, enc)
    logits = _forward_logits(model, enc)
    target_fn = make_target_fn(proc, target_kind)

    out: Dict[str, Any] = {"_model_input_pil": model_input_pil}

    if mode in ("vanilla", "both"):
        model.zero_grad(set_to_none=True)
        target = target_fn(logits)
        target.backward(retain_graph=True)
        grad = enc[vkey].grad
        out["saliency"] = _saliency_map(grad.abs())

    if mode in ("ig", "both"):
        with torch.no_grad():
            inp = enc[vkey].detach()
        kernel = 11
        baseline = F.avg_pool2d(inp, kernel, stride=1, padding=kernel // 2)
        ig_accum = torch.zeros_like(inp)
        for k in range(1, ig_steps + 1):
            alpha = float(k) / ig_steps
            scaled = (baseline + alpha * (inp - baseline)).requires_grad_(True)
            step_enc = {kk: vv for kk, vv in enc.items() if kk != vkey}
            step_enc[vkey] = scaled
            model.zero_grad(set_to_none=True)
            logits_k = _forward_logits(model, step_enc)
            target_k = target_fn(logits_k)
            target_k.backward()
            ig_accum = ig_accum + scaled.grad
        ig = ((inp - baseline) * ig_accum / float(ig_steps)).abs()
        out["ig"] = _saliency_map(ig)

    return out


# ----------------------- Outputs -----------------------

def viz_root_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "viz_out")


def ensure_outdir(base_outdir: Optional[str]) -> str:
    vr = viz_root_dir()
    os.makedirs(vr, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    outdir = os.path.join(vr, (os.path.basename(os.path.normpath(base_outdir)) if base_outdir else ts))
    if base_outdir:
        outdir = os.path.join(vr, f"{os.path.basename(os.path.normpath(base_outdir))}_{ts}")
    os.makedirs(outdir, exist_ok=True)
    return outdir


def purge_empty_viz_out():
    root = viz_root_dir()
    if not os.path.isdir(root):
        return
    for cur, _, files in os.walk(root, topdown=False):
        for fn in files:
            fp = os.path.join(cur, fn)
            try:
                if os.path.getsize(fp) == 0:
                    os.remove(fp)
            except Exception:
                pass
        try:
            if not os.listdir(cur):
                os.rmdir(cur)
        except Exception:
            pass


def _overlay_heatmap_pil(base_pil_for_overlay: Image.Image, arr01: np.ndarray, name: str, outdir: str) -> str:
    over = _overlay_heatmap(base_pil_for_overlay, arr01, alpha=0.35)
    p = os.path.join(outdir, name)
    over.save(p)
    return p


def save_all_outputs(outdir: str, base_pil_for_overlay: Image.Image, gen_text: str, maps: Dict[str, np.ndarray]) -> None:
    raw_path = os.path.join(outdir, "input.modelspace.png")
    base_pil_for_overlay.save(raw_path)

    over_paths = {}
    if "saliency" in maps:
        p = _overlay_heatmap_pil(base_pil_for_overlay, maps["saliency"], "overlay.saliency.png", outdir)
        over_paths["overlay_saliency"] = p
        np.save(os.path.join(outdir, "saliency.npy"), maps["saliency"])
    if "ig" in maps:
        p = _overlay_heatmap_pil(base_pil_for_overlay, maps["ig"], "overlay.integrated_gradients.png", outdir)
        over_paths["overlay_integrated_gradients"] = p
        np.save(os.path.join(outdir, "integrated_gradients.npy"), maps["ig"])

    with open(os.path.join(outdir, "generated.txt"), "w") as f:
        f.write(gen_text.strip() + "\n")

    meta_files = {"input_model_space": raw_path, **over_paths}
    if "saliency" in maps:
        meta_files["saliency_npy"] = os.path.join(outdir, "saliency.npy")
    if "ig" in maps:
        meta_files["integrated_gradients_npy"] = os.path.join(outdir, "integrated_gradients.npy")

    meta = {"generated": gen_text.strip(), "files": meta_files}
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(meta, f, indent=2)

    html = f"""<!doctype html><html><head><meta charset="utf-8"/><title>MedGemma Interpretability</title>
<style>body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:24px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.card{{border:1px solid #ddd;border-radius:12px;padding:12px}}img{{max-width:100%;height:auto;border-radius:8px}}pre{{white-space:pre-wrap;background:#fafafa;padding:12px;border-radius:8px}}@media (max-width:1200px){{.grid{{grid-template-columns:1fr}}}}</style></head>
<body><h1>MedGemma Interpretability</h1><div class="grid">
<div class="card"><h3>Model-Input Image</h3><img src="input.modelspace.png"/></div>
{('<div class="card"><h3>Saliency Overlay</h3><img src="overlay.saliency.png"/></div>' if "saliency" in maps else "")}
{('<div class="card"><h3>Integrated Gradients Overlay</h3><img src="overlay.integrated_gradients.png"/></div>' if "ig" in maps else "")}
</div><h3>Generated Output</h3><pre>{gen_text.strip()}</pre></body></html>"""
    with open(os.path.join(outdir, "index.html"), "w") as f:
        f.write(html)


# ----------------------- CLI / Runner -----------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Interpretability for Med-Gemma + LoRA")
    ap.add_argument("--base", required=True, type=str)
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--image", type=str, default=None)
    ap.add_argument("--csv", type=str, default=None)
    ap.add_argument("--study-id", type=str, default=None)
    ap.add_argument("--row-index", type=int, default=None)
    ap.add_argument("--split", type=str, default=None, choices=["train", "val", "test"])
    ap.add_argument("--batch-all", action="store_true")
    ap.add_argument("--batch-limit", type=int, default=0)
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--purge-viz-out", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=150)
    ap.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--saliency", type=str, default="both", choices=["none", "vanilla", "ig", "both"])
    ap.add_argument("--cpu-saliency", action="store_true")
    ap.add_argument("--ig-steps", type=int, default=12)
    ap.add_argument("--downsample-saliency", type=int, default=0)
    ap.add_argument("--target", type=str, default="stone", choices=["stone", "hydro", "left_right", "size"])
    return ap.parse_args()


def _run_single_case(model, proc, args, pil_img: Image.Image, outdir_leaf: Optional[str] = None):
    outdir = ensure_outdir(outdir_leaf or args.outdir)
    error_fp = os.path.join(outdir, "error.txt")
    try:
        # deterministic text
        gen_text = generate_text(model, proc, pil_img, max_new_tokens=args.max_new_tokens)

        maps_np: Dict[str, np.ndarray] = {}
        base_pil_for_overlay = pil_img

        if args.saliency != "none":
            sal_device = "cpu" if args.cpu_saliency else ("cuda" if CUDA_AVAILABLE else "cpu")
            if sal_device == "cpu" and CUDA_AVAILABLE:
                model.to(dtype=torch.float32, device="cpu")
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass

            with torch.enable_grad():
                raw_maps = compute_saliency(
                    model, proc, pil_img,
                    device=sal_device,
                    ig_steps=args.ig_steps,
                    mode=("both" if args.saliency == "both" else args.saliency),
                    target_kind=args.target,
                    downsample_long=args.downsample_saliency
                )

            base_pil_for_overlay = raw_maps.get("_model_input_pil", pil_img)

            if "saliency" in raw_maps:
                smap = raw_maps["saliency"]
                maps_np["saliency"] = smap.cpu().numpy() if torch.is_tensor(smap) else smap
            if "ig" in raw_maps:
                igmap = raw_maps["ig"]
                maps_np["ig"] = igmap.cpu().numpy() if torch.is_tensor(igmap) else igmap

        save_all_outputs(outdir, base_pil_for_overlay, gen_text, maps_np)
        print(f"OK -> {os.path.join(outdir, 'index.html')}")
    except Exception as e:
        import traceback
        with open(error_fp, "w") as f:
            f.write(str(e) + "\n\n" + traceback.format_exc())
        print(f"[ERROR] See {error_fp}")


def main():
    args = parse_args()

    if args.purge_viz_out:
        purge_empty_viz_out()

    model, proc = load_model_and_processor(args.base, args.adapter, args.dtype)

    if args.batch_all:
        if args.csv is None:
            raise ValueError("--batch-all requires --csv")
        if resolve_annot_path is None or load_table is None or pil_from_row is None:
            raise RuntimeError("Need Retraining.Retraining to batch from CSV.")

        csv_path = resolve_annot_path(args.csv)
        df_all = load_table(csv_path)
        df = df_for_split(df_all, args.split) if args.split else df_all

        n = len(df) if args.batch_limit <= 0 else min(args.batch_limit, len(df))
        print(f"Batch: {n} rows")

        for i in range(n):
            row = df.iloc[i]
            try:
                pil_img = pil_from_row(row)
                try:
                    sid = coalesce_id(row)
                except Exception:
                    sid = None
                leaf = f"{args.outdir or 'batch'}_{sid or f'row{i:05d}'}"
                _run_single_case(model, proc, args, pil_img, outdir_leaf=leaf)
            except Exception as e:
                od = ensure_outdir(f"{args.outdir or 'batch'}_{i:05d}_ERROR")
                with open(os.path.join(od, "error.txt"), "w") as f:
                    import traceback
                    f.write(str(e) + "\n\n" + traceback.format_exc())
        return

    pil_img_full = _pil_from_cli_args(args)
    _run_single_case(model, proc, args, pil_img_full)


if __name__ == "__main__":
    main()
