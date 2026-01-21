#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
heatmap.py — Generate saliency/IG heatmaps for a specific test row (by 1-based --line),
loading the exact CT slice from your dataset and producing Base vs (optional) LoRA overlays.

Example:
  python heatmap.py \
    --base /mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local \
    --adapter /home/patelo1/arcus/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts/checkpoint-132 \
    --csv /home/patelo1/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.test.csv \
    --images /mnt/arcus/lab/project/src/updatedsept/medgemma \
    --line 22 \
    --out ./finalviz/line22 \
    --method saliency

Notes
- --line is 1-based and counts ONLY data rows (header not counted). Internally we convert to row_index = line-1.
- Default target is the Stone decision (Yes/No). Use --target hydro to focus at Hydronephrosis instead.
- If --adapter is omitted, only Base is rendered.
"""

import argparse, os, sys, json, re, math, traceback, inspect
from typing import Dict, Any, Optional, Tuple

import numpy as np
from PIL import Image

import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import PeftModel

# ---------- tiny utils ----------
def _norm(s):
    if s is None: return ""
    if isinstance(s, float) and math.isnan(s): return ""
    return str(s).strip()

def _autocast(device: str):
    return torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device=="cuda"))

def _allowed_keys_for(model) -> set:
    fwd = model.get_base_model().forward if isinstance(model, PeftModel) else model.forward
    try:
        return set(inspect.signature(fwd).parameters.keys())
    except Exception:
        return {
            "input_ids","inputs_embeds","attention_mask",
            "pixel_values","images","vision_inputs","pixel_values_vision",
            "position_ids","past_key_values"
        }

def _sanitize_for_forward(model, batch: Dict[str, Any]) -> Dict[str, Any]:
    allowed = _allowed_keys_for(model)
    pruned = {k: v for k, v in batch.items() if k in allowed}
    has_ids = "input_ids" in pruned and pruned["input_ids"] is not None
    has_emb = "inputs_embeds" in pruned and pruned["inputs_embeds"] is not None
    if has_ids and has_emb:
        pruned.pop("inputs_embeds", None)
        has_emb = False
    if (has_ids and has_emb) or (not has_ids and not has_emb):
        raise ValueError("Need exactly one of input_ids or inputs_embeds after pruning.")
    return pruned

def token_id(proc: AutoProcessor, s: str) -> int:
    ids = proc.tokenizer.encode(s, add_special_tokens=False)
    if not ids:
        raise RuntimeError(f"Cannot encode token: {s}")
    return ids[0]

def _pixel_tensor_from_inputs(batch: Dict[str, Any]) -> Tuple[torch.Tensor, str]:
    for k in ("pixel_values","images","vision_inputs","pixel_values_vision"):
        if k in batch:
            t = batch[k]
            if isinstance(t, (list, tuple)):
                if not t: continue
                t = t[0]
            return t, k
    raise KeyError(f"No pixel tensor in inputs; have keys: {list(batch.keys())}")

# ---------- CSV & image ----------
import pandas as pd
try:
    import SimpleITK as sitk
except Exception:
    sitk = None

SOFT_WL, SOFT_WW   = 40, 400
BONE_WL, BONE_WW   = 300, 1500
STONE_WL, STONE_WW = 400, 1600

def _uint8_window(arr2d: np.ndarray, level: float, width: float) -> np.ndarray:
    lo = level - width/2.0
    hi = level + width/2.0
    arr = np.clip(arr2d, lo, hi)
    out = (arr - lo) / (hi - lo + 1e-6) * 255.0
    return out.astype(np.uint8)

def triwindow_rgb(arr2d: np.ndarray) -> Image.Image:
    r = _uint8_window(arr2d, BONE_WL,  BONE_WW)
    g = _uint8_window(arr2d, SOFT_WL,  SOFT_WW)
    b = _uint8_window(arr2d, STONE_WL, STONE_WW)
    return Image.fromarray(np.stack([r,g,b], axis=-1), mode="RGB")

def looks_like_hu(arr2d: np.ndarray) -> bool:
    p1, p99 = np.percentile(arr2d, [1,99])
    med = np.median(arr2d)
    return (-1200 <= p1 <= 300) and (-400 <= med <= 400) and (p99 <= 4000)

def _parse_centroid(s: str):
    s = _norm(s).strip("[]()")
    if not s or s.lower() == "no stone detected": return None
    parts = [p for p in re.split(r"[,\s]+", s) if p]
    if len(parts) < 3: return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except Exception:
        return None

def _is_index_like(coord, img) -> bool:
    sx, sy, sz = img.GetSize()
    return (-10 <= coord[0] <= sx+10) and (-10 <= coord[1] <= sy+10) and (-10 <= coord[2] <= sz+10)

def _clamp_int(v, lo, hi): return max(lo, min(int(round(v)), hi))

def load_row_by_line(csv_path: str, line_1_based: int) -> pd.Series:
    """line_1_based counts ONLY data rows (header not counted). row_index = line-1."""
    df = pd.read_csv(csv_path)
    df = df.reset_index(drop=True)
    # Insert synthetic '_gt_row_index' that matches your 'row_index' notion
    df["_gt_row_index"] = np.arange(len(df), dtype=int)
    # Convert 1-based data-line to 0-based row index:
    target_idx = int(line_1_based) - 1
    if target_idx < 0 or target_idx >= len(df):
        raise IndexError(f"--line {line_1_based} out of range (1..{len(df)})")
    return df.iloc[target_idx]

def pil_from_gt_row(row: pd.Series, image_dir: str) -> Image.Image:
    sid = _norm(row.get("study_id"))
    if not sid:
        raise FileNotFoundError("Row missing study_id.")
    cand = [
        os.path.join(image_dir, f"{sid}.nii.gz"),
        os.path.join(image_dir, f"{sid}.nii"),
        os.path.join(image_dir, f"{sid}.png"),
        os.path.join(image_dir, f"{sid}.jpg"),
    ]
    path = None
    for p in cand:
        if os.path.exists(p):
            path = p; break
    if path is None:
        fp = _norm(row.get("filepath", ""))
        if fp and os.path.exists(fp):
            path = fp
    if path is None:
        raise FileNotFoundError(f"No image for study {sid} under {image_dir}/ or in 'filepath'.")

    if path.endswith(".nii") or path.endswith(".nii.gz"):
        if sitk is None:
            raise RuntimeError("SimpleITK not installed; cannot read NIfTI.")
        img = sitk.ReadImage(path)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # [Z, Y, X]
        _, y_dim, _ = arr.shape
        y_index = y_dim // 2
        c = _parse_centroid(row.get("centroid", ""))
        if c is not None:
            if _is_index_like(c, img):
                y_index = _clamp_int(c[1], 0, y_dim-1)
            else:
                try:
                    cidx = img.TransformPhysicalPointToContinuousIndex(c)
                    y_index = _clamp_int(cidx[1], 0, y_dim-1)
                except Exception:
                    pass
        sl = arr[:, y_index, :]
        if looks_like_hu(sl):
            return triwindow_rgb(sl)
        mm = (255.0 * (sl - sl.min()) / (np.ptp(sl) + 1e-8)).astype(np.uint8)
        return Image.fromarray(mm, mode="L").convert("RGB")
    else:
        return Image.open(path).convert("RGB")

# ---------- model & proc, prompts ----------
SYSTEM_TXT = (
    "You are a radiologist writing a concise CT abdomen report. "
    "Bright/hyperattenuating foci in kidneys usually represent stones."
)

PROMPT_STONE = (
    "Analyze this coronal CT slice and answer in EXACTLY four lines:\n"
    "Stone detected: Yes/No\n"
    "Stone location: left/right/none (kidney)\n"
    "SizeY (mm): <number>\n"
    "Hydronephrosis: Yes/No/Unknown"
)
PROMPT_HYDRO = PROMPT_STONE + "\n\nFocus particularly on the 'Hydronephrosis:' line."

def load_model_and_proc(base_path: str, adapter_path: Optional[str], device: str):
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        base_path, trust_remote_code=True, torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    proc = AutoProcessor.from_pretrained(base_path, trust_remote_code=True)
    model.eval()
    return model, proc

def build_inputs(proc: AutoProcessor, image: Image.Image, text: str, device: str):
    messages = [
        {"role": "system", "content": SYSTEM_TXT},
        {"role": "user", "content": [{"type":"image"}, {"type":"text","text": text}]},
    ]
    toks = proc.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    img_enc = proc.images_processor(images=image, return_tensors="pt")
    inputs = {"input_ids": toks.to(device)}
    for k,v in img_enc.items():
        inputs[k] = v.to(device)
    return inputs

# ---------- saliency / IG ----------
def _clean_scale(heat: np.ndarray, p_hi=99.0) -> np.ndarray:
    heat = np.nan_to_num(heat, nan=0.0, posinf=0.0, neginf=0.0)
    hi = np.percentile(heat, p_hi)
    if hi <= 0: hi = heat.max() if heat.max() > 0 else 1.0
    return np.clip(heat / (hi + 1e-8), 0.0, 1.0)

def overlay(rgb: Image.Image, heat: np.ndarray, out_path: str, alpha=0.75):
    import matplotlib.pyplot as plt
    base = rgb.convert("RGBA")
    heat = _clean_scale(heat)
    hm = Image.fromarray((heat*255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    cmap = plt.get_cmap("jet")
    colored = (cmap(np.array(hm)/255.0)*255).astype(np.uint8)
    blend = Image.blend(base, Image.fromarray(colored, "RGBA"), alpha)
    blend.save(out_path)

def save_gray(heat: np.ndarray, out_path: str):
    Image.fromarray((_clean_scale(heat)*255).astype(np.uint8), mode="L").save(out_path)

def diff_maps(base_heat: np.ndarray, lora_heat: np.ndarray, out_dir: str, tag: str):
    s = np.nan_to_num(lora_heat - base_heat, nan=0.0)
    q = np.percentile(np.abs(s), 99.0); q = q if q>0 else (np.max(np.abs(s)) or 1.0)
    signed = np.clip((s/(q+1e-8)*0.5)+0.5, 0.0, 1.0)
    Image.fromarray((signed*255).astype(np.uint8), "L").save(os.path.join(out_dir, f"{tag}.diff_signed.png"))
    Image.fromarray((_clean_scale(np.abs(s))*255).astype(np.uint8), "L").save(os.path.join(out_dir, f"{tag}.diff_abs.png"))

@torch.inference_mode(False)
def saliency(model, proc, pil_img: Image.Image, device: str, target: str):
    text = PROMPT_HYDRO if target == "hydro" else PROMPT_STONE
    inputs = build_inputs(proc, pil_img, text, device)
    # gradient wrt pixels
    for k in inputs:
        if isinstance(inputs[k], torch.Tensor):
            inputs[k] = inputs[k].to(device)
    pix, pix_k = _pixel_tensor_from_inputs(inputs)
    inputs[pix_k] = pix.detach().requires_grad_(True)

    yes_id = token_id(proc, "Yes")
    no_id  = token_id(proc, "No")
    with _autocast(device):
        out = model(**_sanitize_for_forward(model, inputs))
        last = out.logits.shape[1] - 1
        score = (out.logits[:, last, yes_id] - out.logits[:, last, no_id]).sum()
    grad = torch.autograd.grad(score, inputs[pix_k], retain_graph=False, create_graph=False)[0]
    g = grad[0].detach().cpu().numpy()
    return np.sqrt((g**2).sum(axis=0))

@torch.inference_mode(False)
def ig(model, proc, pil_img: Image.Image, device: str, target: str, steps: int = 32):
    text = PROMPT_HYDRO if target == "hydro" else PROMPT_STONE
    img_np  = np.array(pil_img).astype(np.float32)/255.0
    base_np = (img_np*0.25).astype(np.float32)
    img_t  = torch.from_numpy(img_np).permute(2,0,1).unsqueeze(0).to(device)
    base_t = torch.from_numpy(base_np).permute(2,0,1).unsqueeze(0).to(device)
    total = None
    yes_id = token_id(proc, "Yes"); no_id = token_id(proc, "No")
    for s in range(1, steps+1):
        a = s/steps
        mix = base_t*(1-a) + img_t*a
        mix_pil = Image.fromarray((mix[0].permute(1,2,0).clamp(0,1).cpu().numpy()*255).astype(np.uint8))
        inputs = build_inputs(proc, mix_pil, text, device)
        for k in inputs:
            if isinstance(inputs[k], torch.Tensor):
                inputs[k] = inputs[k].to(device)
        pix, pix_k = _pixel_tensor_from_inputs(inputs)
        inputs[pix_k] = pix.detach().requires_grad_(True)
        with _autocast(device):
            out = model(**_sanitize_for_forward(model, inputs))
            last = out.logits.shape[1] - 1
            score = (out.logits[:, last, yes_id] - out.logits[:, last, no_id]).sum()
        grad = torch.autograd.grad(score, inputs[pix_k], retain_graph=False, create_graph=False)[0]
        total = grad if total is None else (total + grad)
    avg = (total/steps)[0].detach().cpu().numpy()
    return np.sqrt((avg**2).sum(axis=0))

def side_by_side(left_path: str, right_path: str, labels=("Base","LoRA"), out_path="side_by_side.png"):
    L = Image.open(left_path).convert("RGB")
    R = Image.open(right_path).convert("RGB")
    pad = 56
    W = L.width + R.width
    H = max(L.height, R.height) + pad
    canvas = Image.new("RGB", (W, H), (255,255,255))
    import PIL.ImageDraw as ImageDraw, PIL.ImageFont as ImageFont
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except:
        font = ImageFont.load_default()
    lw = draw.textlength(labels[0], font=font)
    rw = draw.textlength(labels[1], font=font)
    draw.text(((L.width - lw)//2, 10), labels[0], fill=(0,0,0), font=font)
    draw.text((L.width + (R.width - rw)//2, 10), labels[1], fill=(0,0,0), font=font)
    canvas.paste(L, (0, pad)); canvas.paste(R, (L.width, pad))
    canvas.save(out_path)

# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="Path to Med-Gemma base")
    ap.add_argument("--adapter", default=None, help="Optional LoRA checkpoint dir")
    ap.add_argument("--csv", required=True, help="combined_reports_random.with_split.test.csv")
    ap.add_argument("--images", required=True, help="Directory with study_id.{nii.gz|nii|png|jpg}")
    ap.add_argument("--line", type=int, required=True, help="1-based data row in CSV (header not counted)")
    ap.add_argument("--out", default="./finalviz/line", help="Output directory")
    ap.add_argument("--method", choices=["saliency","ig"], default="saliency")
    ap.add_argument("--ig-steps", type=int, default=32)
    ap.add_argument("--target", choices=["stone","hydro"], default="stone", help="Which decision to focus the attribution on")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # 1) Fetch desired GT row (line -> zero-based row_index)
    row = load_row_by_line(args.csv, args.line)
    sid = _norm(row.get("study_id"))
    row_index = int(row["_gt_row_index"])
    tag = f"{sid}_row{row_index}"
    out_dir = os.path.join(args.out, tag)
    os.makedirs(out_dir, exist_ok=True)

    # 2) Reconstruct CT slice
    pil_img = pil_from_gt_row(row, args.images)

    # 3) Load models/processors
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model, base_proc = load_model_and_proc(args.base, None, device)

    # 4) Compute Base heatmap
    if args.method == "saliency":
        base_heat = saliency(base_model, base_proc, pil_img, device, args.target)
    else:
        base_heat = ig(base_model, base_proc, pil_img, device, args.target, steps=args.ig_steps)

    base_overlay = os.path.join(out_dir, "base_overlay.png")
    base_raw     = os.path.join(out_dir, "base_raw.png")
    overlay(pil_img, base_heat, base_overlay, alpha=0.75)
    save_gray(base_heat, base_raw)

    # 5) Optional LoRA comparison
    lora_overlay = lora_raw = sbs = diff_s = diff_a = None
    if args.adapter:
        lora_model, lora_proc = load_model_and_proc(args.base, args.adapter, device)
        if args.method == "saliency":
            lora_heat = saliency(lora_model, lora_proc, pil_img, device, args.target)
        else:
            lora_heat = ig(lora_model, lora_proc, pil_img, device, args.target, steps=args.ig_steps)

        lora_overlay = os.path.join(out_dir, "lora_overlay.png")
        lora_raw     = os.path.join(out_dir, "lora_raw.png")
        overlay(pil_img, lora_heat, lora_overlay, alpha=0.75)
        save_gray(lora_heat, lora_raw)

        diff_s = os.path.join(out_dir, f"{tag}.diff_signed.png")
        diff_a = os.path.join(out_dir, f"{tag}.diff_abs.png")
        diff_maps(base_heat, lora_heat, out_dir, tag)
        sbs = os.path.join(out_dir, "side_by_side.png")
        side_by_side(base_overlay, lora_overlay,
                     labels=("Base (focus: "+args.target+")", "LoRA (focus: "+args.target+")"),
                     out_path=sbs)

    # 6) Emit a tiny meta json for bookkeeping
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump({
            "study_id": sid,
            "row_index": row_index,
            "source_csv": args.csv,
            "image_dir": args.images,
            "model": args.base,
            "adapter": args.adapter,
            "method": args.method,
            "ig_steps": args.ig_steps if args.method == "ig" else None,
            "target": args.target,
            "outputs": {
                "base_overlay": base_overlay,
                "base_raw": base_raw,
                "lora_overlay": lora_overlay,
                "lora_raw": lora_raw,
                "diff_signed": diff_s,
                "diff_abs": diff_a,
                "side_by_side": sbs
            }
        }, f, indent=2)

    print(f"[OK] Saved heatmaps to: {out_dir}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
