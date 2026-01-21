#!/usr/bin/env python3
# eval_baseline_preds.py — generate ONLY predictions CSV for the test split

import os, re, math, json, glob, random
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import SimpleITK as sitk
from PIL import Image
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from contextlib import contextmanager

# ---------- Safety ----------
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

@contextmanager
def dynamo_disabled():
    try:
        import torch._dynamo as dynamo
        with torch._dynamo.disable():
            yield
    except Exception:
        yield

# ---------- Config (paths + constants) ----------
MODEL_DIR  = os.environ.get("MEDGEMMA_MODEL_DIR", "/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local")
IMAGE_DIR  = os.environ.get("MEDGEMMA_IMAGE_DIR", "/mnt/arcus/lab/project/src/updatedsept/medgemma")
ANNOT_PATH = os.environ.get("MEDGEMMA_ANNOT", "/mnt/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.with_split.csv")
OUTPUT_DIR = os.environ.get("MEDGEMMA_BASELINE_OUT", "/mnt/arcus/lab/project/src/medgemma/Full_pipeline/medgemma_baseline_preds")

SYSTEM_TXT = ("You are a radiologist writing a concise CT abdomen report. "
              "Bright/hyperattenuating foci in the kidneys usually represent stones.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 2048
SEED = 42

# Windowing (tri-window RGB) — match training
SOFT_WL, SOFT_WW   = 40, 400
BONE_WL, BONE_WW   = 300, 1500
STONE_WL, STONE_WW = 400, 1600

# ---------- Regex / Parsers (match training) ----------
NUM_RE      = re.compile(r"[-+]?\d*\.?\d+")
SPLIT_RE    = re.compile(r"\s*[│|?]\s*")
CLEAN_COLON = re.compile(r"\s*:\s*")
YES_RE      = re.compile(r"\byes\b", re.I)
NO_RE       = re.compile(r"\bno\b", re.I)
UNK_RE      = re.compile(r"\bunknown\b", re.I)

SIZEY_RE = re.compile(r"\bSizeY\s*\(mm\)\s*:\s*([0-9]+)", re.I)
STONE_RE = re.compile(r"\bStone detected\s*:\s*(yes|no)\b", re.I)
LOC_RE   = re.compile(r"\bStone location\s*:\s*([^\n\r]+)", re.I)
HYDRO_RE = re.compile(r"\bHydronephrosis\s*:\s*(yes|no)\b", re.I)

def _s(x): return "" if (x is None or (isinstance(x, float) and math.isnan(x))) else str(x)
def _norm(s: str) -> str:
    s = _s(s); s = s.strip().strip('"').strip("'"); return re.sub(r"\s+", " ", s)

def split_fields(gt: str) -> Dict[str,str]:
    if not gt: return {}
    parts = [p for p in SPLIT_RE.split(gt) if p.strip()]
    out = {}
    for p in parts:
        if ":" in p:
            k, v = CLEAN_COLON.split(p, 1)
            out[k.strip().lower()] = v.strip()
    return out

def parse_bool_free(s: str) -> Optional[bool]:
    if not s: return None
    t = s.strip().lower()
    if UNK_RE.search(t): return None
    if YES_RE.search(t): return True
    if NO_RE.search(t):  return False
    return None

ALIASES = {
    "stone detet": "stone_detected_field",
    "(x) report exists": "report_exists",
    "equivalent_ellipsoid_diameter_mm": "equiv_ellipsoid_mm",
    "hydroureteronephrosis or hydronephrosis": "associated_conditions",
    "groundtruth": "groundtruth",
    "Groundtruth": "groundtruth",
    "Location": "location",
    "study_id_prefix": "study_id_prefix",
    "study_id": "study_id",
    "laterality": "laterality",
    "centroid": "centroid",
    "Measure": "measure",
    "Measure.1": "measure.1",
    "Measure.2": "measure.2",
    "stone_detected_field": "stone_detected_field",
    "location": "location",
    "associated_conditions": "associated_conditions",
    "report_exists": "report_exists",
    "equiv_ellipsoid_mm": "equiv_ellipsoid_mm",
    "split": "split",
    "filepath": "filepath",
}

def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    ren = {}
    for c in df.columns:
        cc = c.strip().strip(",")
        if cc.lower().startswith("unnamed"):
            ren[c] = None
        else:
            ren[c] = ALIASES.get(cc, ALIASES.get(cc.strip(), ALIASES.get(cc.lower(), cc)))
    kept = [c for c in df.columns if ren[c] is not None]
    df = df[kept].copy()
    df.columns = [ren[c] for c in kept]
    return df

def coalesce_id(row: pd.Series) -> str:
    a = _norm(row.get("study_id_prefix", ""))
    b = _norm(row.get("study_id", ""))
    return a or b

def image_path_from_row(row: pd.Series) -> Optional[str]:
    sid = coalesce_id(row)
    if not sid: return None
    cand = [
        os.path.join(IMAGE_DIR, f"{sid}.nii.gz"),
        os.path.join(IMAGE_DIR, f"{sid}.nii"),
        os.path.join(IMAGE_DIR, f"{sid}.jpg"),
        os.path.join(IMAGE_DIR, f"{sid}.png"),
    ]
    for p in cand:
        if os.path.exists(p): return p
    nifti = _norm(row.get("filepath",""))
    if nifti and os.path.exists(nifti): return nifti
    return None

def _clean_loc(s: str) -> str:
    s = _norm(s).lower()
    if s in ["", "none", "non", "null", "n/a", "na", "unknown"]:
        return ""
    return s

def _nums_in(s: str) -> List[float]:
    return [float(x) for x in NUM_RE.findall(_s(s))]

def _first_present(row: pd.Series, keys: List[str]) -> str:
    for k in keys:
        if k in row:
            val = row.get(k)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                return str(val)
    return ""

def parse_gt_primary_from_columns(row: pd.Series) -> Dict[str, Any]:
    stone_field = _norm(_first_present(row, ["stone_detected_field", "stone detet"]))
    stone = parse_bool_free(stone_field)
    if stone is None:
        gt_raw = _norm(_first_present(row, ["groundtruth", "Groundtruth"]))
        if gt_raw:
            f = split_fields(gt_raw)
            stone = parse_bool_free(f.get("stone detected", ""))

    loc = _clean_loc(_first_present(row, ["location", "Location"]))
    if not loc:
        gt_raw = _norm(_first_present(row, ["groundtruth", "Groundtruth"]))
        if gt_raw:
            f = split_fields(gt_raw)
            loc = _clean_loc(f.get("location", ""))

    size_y = None
    ellip = _norm(_first_present(row, ["equiv_ellipsoid_mm", "equivalent_ellipsoid_diameter_mm"]))
    nums = _nums_in(ellip)
    if len(nums) >= 2:
        size_y = nums[1]
    else:
        for key in ["measure.1", "Measure.1", "Measure 1", "Measure_1", "Measure1"]:
            if key in row:
                try:
                    val = row[key]
                    if pd.notna(val):
                        size_y = float(val)
                        break
                except Exception:
                    pass
        if size_y is None:
            gt_raw = _norm(_first_present(row, ["groundtruth", "Groundtruth"]))
            if gt_raw:
                f = split_fields(gt_raw)
                gtn = _nums_in(f.get("size", "") or f.get("size (mm)", ""))
                if len(gtn) >= 2:
                    size_y = gtn[1]

    hydro_txt = _norm(_first_present(row, ["associated_conditions", "hydroureteronephrosis or hydronephrosis"]))
    hydro = parse_bool_free(hydro_txt)
    if hydro is None:
        gt_raw = _norm(_first_present(row, ["groundtruth", "Groundtruth"]))
        if gt_raw:
            f = split_fields(gt_raw)
            hydro = parse_bool_free(
                f.get("associated conditions (hydroureteronephrosis or hydronephrosis)", "")
                or f.get("hydroureteronephrosis or hydronephrosis", "")
                or f.get("hydronephrosis", "")
            )
    return {"stone": stone, "loc": loc, "size_y": size_y, "hydro": hydro}

def parse_gt_row(row: pd.Series) -> Dict[str, Any]:
    gt = parse_gt_primary_from_columns(row)
    if not gt["loc"]:
        gt["loc"] = ""
    if gt["stone"] is None:
        cent = _norm(_first_present(row, ["centroid"]))
        if cent.lower() == "no stone detected":
            gt["stone"] = False
    return gt

def resolve_annot_path(path_hint: str) -> str:
    env_p = os.environ.get("MEDGEMMA_ANNOT", "").strip()
    cand = []
    if env_p: cand.append(env_p)
    if path_hint: cand.append(path_hint)
    def variants(p: str):
        out = [p]
        if "/project/src/" in p and "/lab/" not in p:
            out.append(p.replace("/mnt/arcus/project/src/", "/mnt/arcus/lab/project/src/"))
        if "/lab/project/src/" in p:
            out.append(p.replace("/mnt/arcus/lab/project/src/", "/mnt/arcus/project/src/"))
        return out
    base = os.path.basename(path_hint or "")
    roots = [
        "/mnt/arcus/lab/project/src/medgemma/Full_pipeline",
        "/mnt/arcus/project/src/medgemma/Full_pipeline",
        "/home/patelo1/arcus/project/src/medgemma/Full_pipeline",
        os.getcwd(),
    ]
    for v in list(cand): cand.extend(variants(v))
    cand = [c for c in cand if c]
    for c in list(cand):
        if os.path.isfile(c): return c
    if base:
        for r in roots:
            for g in glob.glob(os.path.join(r, base)):
                if os.path.isfile(g): return g
            for g in glob.glob(os.path.join(r, "**", base), recursive=True):
                if os.path.isfile(g): return g
    names = ["combined_reports_random.csv","combined_stones_random.csv","combined_reports.csv","combined.csv"]
    for r in roots:
        for n in names:
            for g in glob.glob(os.path.join(r, n)):
                if os.path.isfile(g): return g
    raise FileNotFoundError("Could not find annotations CSV. Set MEDGEMMA_ANNOT or fix ANNOT_PATH.")

def load_table(path: str) -> pd.DataFrame:
    p = resolve_annot_path(path)
    df = pd.read_excel(p) if p.lower().endswith(".xlsx") else pd.read_csv(p)
    return _clean_columns(df)

# ---------- Imaging (coronal Y) ----------
def _to_uint8_window(arr2d: np.ndarray, level: float, width: float) -> np.ndarray:
    lower = level - width / 2.0
    upper = level + width / 2.0
    arr = np.clip(arr2d, lower, upper)
    out = (arr - lower) / (upper - lower + 1e-6) * 255.0
    return out.astype(np.uint8)

def make_triwindow_rgb(arr2d: np.ndarray) -> Image.Image:
    r = _to_uint8_window(arr2d, BONE_WL,  BONE_WW)
    g = _to_uint8_window(arr2d, SOFT_WL,  SOFT_WW)
    b = _to_uint8_window(arr2d, STONE_WL, STONE_WW)
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")

def looks_like_hu(arr2d: np.ndarray) -> bool:
    p1, p99 = np.percentile(arr2d, [1, 99])
    med = np.median(arr2d)
    return (-1200 <= p1 <= 300) and (-400 <= med <= 400) and (p99 <= 4000)

def _parse_centroid(s: str) -> Optional[Tuple[float,float,float]]:
    s = _norm(s)
    if not s or s.lower() == "no stone detected": return None
    s = s.strip("[]()")
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3: return None
    try: return (float(parts[0]), float(parts[1]), float(parts[2]))
    except Exception: return None

def _is_index_like(coord: Tuple[float,float,float], img: sitk.Image) -> bool:
    sx, sy, sz = img.GetSize()
    return (-10 <= coord[0] <= sx + 10) and (-10 <= coord[1] <= sy + 10) and (-10 <= coord[2] <= sz + 10)

def _clamp_int(v: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(v)), hi))

def pil_from_row(row: pd.Series) -> Image.Image:
    p = image_path_from_row(row)
    if p is None: raise FileNotFoundError("no image found")
    if p.endswith(".nii") or p.endswith(".nii.gz"):
        img = sitk.ReadImage(p)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (z, y, x)
        z_dim, y_dim, x_dim = arr.shape
        y_index = y_dim // 2
        cent_raw = _norm(row.get("centroid", ""))
        c = _parse_centroid(cent_raw)
        if c is not None:
            if _is_index_like(c, img):
                y_index = _clamp_int(c[1], 0, y_dim - 1)  # centroid is (x,y,z)
            else:
                try:
                    cidx = img.TransformPhysicalPointToContinuousIndex(c)
                    y_index = _clamp_int(cidx[1], 0, y_dim - 1)
                except Exception:
                    y_index = y_dim // 2
        sl = arr[:, y_index, :]  # coronal
        if looks_like_hu(sl):
            return make_triwindow_rgb(sl)
        mm = (255.0 * (sl - sl.min()) / (np.ptp(sl) + 1e-8)).astype(np.uint8)
        return Image.fromarray(mm, mode="L").convert("RGB")
    else:
        return Image.open(p).convert("RGB")

# ---------- Generation & extraction ----------
def extract_pred(txt: str) -> Dict[str,Any]:
    d = {}
    m = SIZEY_RE.search(txt); d["size_y"] = int(m.group(1)) if m else None
    m = STONE_RE.search(txt); d["stone"]  = (m.group(1).lower()=="yes") if m else None
    m = LOC_RE.search(txt);   d["loc"]    = _norm(m.group(1)).lower() if m else None
    if d.get("loc") in ["none","non","n/a","na","", "unknown"]: d["loc"] = ""
    m = HYDRO_RE.search(txt); d["hydro"]  = (m.group(1).lower()=="yes") if m else None
    return d

def generate_text(model, proc, pil_img, max_new_tokens=150):
    msgs = [
        {"role":"system","content":[{"type":"text","text":SYSTEM_TXT}]},
        {"role":"user","content":[
            {"type":"text","text":"Please analyze the renal CT slice and reply with exactly these lines:\n"
                                  "Stone detected: Yes or No\n"
                                  "Stone location: <location or none>\n"
                                  "SizeY (mm): <integer>\n"
                                  "Hydronephrosis: yes or no\n"
                                  "No extra text."},
            {"type":"image","image":pil_img}
        ]}
    ]
    enc = proc.apply_chat_template(
        msgs,
        add_generation_prompt=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    ).to(DEVICE)
    input_len = enc["input_ids"].shape[-1]
    was_training = model.training
    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        try: model.gradient_checkpointing_disable()
        except Exception: pass
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True
    with torch.no_grad():
        with dynamo_disabled():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(proc.tokenizer, "eos_token_id", 0),
            )
    if was_training: model.train()
    return proc.tokenizer.decode(out[0][input_len:], skip_special_tokens=True)

# ---------- Model (BASELINE, no LoRA) ----------
def build_baseline_model_and_processor():
    m = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
    )
    p = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    if getattr(p, "tokenizer", None) and getattr(p.tokenizer, "pad_token_id", None) is None:
        eos_id = getattr(p.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            p.tokenizer.pad_token_id = eos_id
    if hasattr(m, "gradient_checkpointing_disable"):
        try: m.gradient_checkpointing_disable()
        except Exception: pass
    if hasattr(m.config, "use_cache"): m.config.use_cache = True
    return m, p

# ---------- Util ----------
def require_split_column(df: pd.DataFrame) -> None:
    if "split" not in df.columns:
        raise RuntimeError("CSV must include a 'split' column with values in {train,val,test}.")

def df_for_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    return df[df["split"].astype(str).str.lower() == split_name.lower()].copy()

# ---------- Main ----------
def main():
    # seeds
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

    # fresh out dir (only predictions live here)
    if os.path.isdir(OUTPUT_DIR):
        import shutil
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # data
    df_all = load_table(ANNOT_PATH)
    require_split_column(df_all)
    df_test = df_for_split(df_all, "test")
    if len(df_test) == 0:
        # still write a small note so downstream scripts can detect the state
        with open(os.path.join(OUTPUT_DIR, "predictions.test.csv"), "w") as f:
            f.write("")  # empty file
        return

    # validate & collect usable rows
    usable_rows: List[int] = []
    test_df_reset = df_test.reset_index(drop=True)
    for i, r in test_df_reset.iterrows():
        p = image_path_from_row(r)
        if not p: continue
        try:
            _ = pil_from_row(r)
        except Exception:
            continue
        usable_rows.append(i)

    if not usable_rows:
        with open(os.path.join(OUTPUT_DIR, "predictions.test.csv"), "w") as f:
            f.write("")
        return

    # dump used rows
    pd.DataFrame(
        [{"row_index": i, "id": coalesce_id(test_df_reset.iloc[i])} for i in usable_rows]
    ).to_csv(os.path.join(OUTPUT_DIR, "used_rows.test.csv"), index=False)

    # model
    model, proc = build_baseline_model_and_processor()
    model.to(DEVICE)
    model.eval()

    # inference only — build same schema as training script’s predictions.test.csv
    records = []
    for idx in usable_rows:
        row = test_df_reset.iloc[idx]
        rid = coalesce_id(row)
        gt = parse_gt_row(row)  # keep GT columns so downstream eval can diff files one-to-one
        pil_img = pil_from_row(row)
        with torch.no_grad():
            with dynamo_disabled():
                pred_txt = generate_text(model, proc, pil_img, 150)
        pred = extract_pred(pred_txt)
        records.append({
            "id": rid,
            "gt_stone": gt["stone"],
            "pred_stone": pred.get("stone"),
            "gt_loc": gt["loc"],
            "pred_loc": pred.get("loc"),
            "gt_size_y": gt["size_y"],
            "pred_size_y": pred.get("size_y"),
            "gt_hydro": gt["hydro"],
            "pred_hydro": pred.get("hydro"),
            "pred_text": pred_txt
        })

    pd.DataFrame(records).to_csv(os.path.join(OUTPUT_DIR, "predictions.test.csv"), index=False)
    print(f"Wrote {len(records)} predictions -> {os.path.join(OUTPUT_DIR, 'predictions.test.csv')}")

if __name__ == "__main__":
    main()
