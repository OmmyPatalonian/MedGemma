import os, re, math, random, json, glob, shutil
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import SimpleITK as sitk
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    Trainer,
    TrainingArguments,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from contextlib import contextmanager

# ---------- Hard-disable TorchDynamo for inference safety ----------
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

@contextmanager
def dynamo_disabled():
    """Context that disables TorchDynamo if available, for safe eager execution."""
    try:
        import torch._dynamo as dynamo
        with torch._dynamo.disable():
            yield
    except Exception:
        yield

# ---------- Paths / Hyperparams ----------
MODEL_DIR = "/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
IMAGE_DIR  = "/mnt/arcus/lab/project/src/updatedsept/medgemma"
ANNOT_PATH = "/mnt/arcus/project/src/MedGemma2/combined_reports_random.with_split.csv"
OUTPUT_DIR = "/mnt/arcus/lab/project/src/MedGemma2/medgemma_lora_ckpts"

BATCH_SIZE = 1
EPOCHS     = 3
LR         = 3e-5
MAX_LEN    = 2048
SIZE_TOL   = 2.0
SYSTEM_TXT = ("You are a radiologist writing a concise CT abdomen report. "
              "Bright/hyperattenuating foci in the kidneys usually represent stones.")
IGNORE     = -100
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

# Windowing (tri-window RGB)
SOFT_WL, SOFT_WW   = 40, 400
BONE_WL, BONE_WW   = 300, 1500
STONE_WL, STONE_WW = 400, 1600

# ---------- Regex helpers ----------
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

# ---------- Small utils ----------
def _s(x):
    return "" if (x is None or (isinstance(x, float) and math.isnan(x))) else str(x)

def _norm(s: str) -> str:
    s = _s(s)
    s = s.strip().strip('"').strip("'")
    s = re.sub(r"\s+", " ", s)
    return s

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

def parse_bool_strict(s: str) -> Optional[bool]:
    if not s: return None
    t = s.strip().lower().strip(",")
    if t in ["yes","y","true","1"]: return True
    if t in ["no","n","false","0"]: return False
    if t in ["unknown","","n/a","na","none"]: return None
    return None

# ---------- Column normalization ----------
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
            ren[c] = None  # mark to drop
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
    if not sid:
        return None
    cand = [
        os.path.join(IMAGE_DIR, f"{sid}.nii.gz"),
        os.path.join(IMAGE_DIR, f"{sid}.nii"),
        os.path.join(IMAGE_DIR, f"{sid}.jpg"),
        os.path.join(IMAGE_DIR, f"{sid}.png"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    nifti = _norm(row.get("filepath", ""))
    if nifti and os.path.exists(nifti):
        return nifti
    return None

def _clean_loc(s: str) -> str:
    s = _norm(s).lower()
    if s in ["", "none", "non", "null", "n/a", "na", "unknown"]:
        return ""
    return s

def _nums_in(s: str) -> List[float]:
    return [float(x) for x in NUM_RE.findall(_s(s))]

# ---------- Robust accessors over old/new headers ----------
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

# ---------- IO ----------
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
        "/mnt/arcus/lab/project/src/MedGemma2",
        "/mnt/arcus/project/src/MedGemma2",
        "/home/patelo1/arcus/project/src/MedGemma2",
        os.getcwd(),
    ]
    for v in list(cand):
        cand.extend(variants(v))
    cand = [c for c in cand if c and c not in ("", None)]
    for c in list(cand):
        if os.path.isfile(c):
            return c
    if base:
        for r in roots:
            for g in glob.glob(os.path.join(r, base)):
                if os.path.isfile(g):
                    return g
            for g in glob.glob(os.path.join(r, "**", base), recursive=True):
                if os.path.isfile(g):
                    return g
    names = [
        "combined_reports_random.csv",
        "combined_stones_random.csv",
        "combined_reports.csv",
        "combined.csv",
    ]
    for r in roots:
        for n in names:
            for g in glob.glob(os.path.join(r, n)):
                if os.path.isfile(g):
                    return g
    raise FileNotFoundError(
        "Could not find annotations CSV. Tried hint/env and common locations. "
        "Set MEDGEMMA_ANNOT or fix ANNOT_PATH."
    )

def load_table(path: str) -> pd.DataFrame:
    p = resolve_annot_path(path)
    df = pd.read_excel(p) if p.lower().endswith(".xlsx") else pd.read_csv(p)
    df = _clean_columns(df)
    return df

# ---------- Imaging ----------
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
    if not s or s.lower() == "no stone detected":
        return None
    s = s.strip("[]()")
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        return None
    try:
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except Exception:
        return None

def _is_index_like(coord: Tuple[float,float,float], img: sitk.Image) -> bool:
    sx, sy, sz = img.GetSize()
    return (-10 <= coord[0] <= sx + 10) and (-10 <= coord[1] <= sy + 10) and (-10 <= coord[2] <= sz + 10)

def _clamp_int(v: float, lo: int, hi: int) -> int:
    return max(lo, min(int(round(v)), hi))

def pil_from_row(row: pd.Series) -> Image.Image:
    p = image_path_from_row(row)
    if p is None:
        raise FileNotFoundError("no image found")
    if p.endswith(".nii") or p.endswith(".nii.gz"):
        img = sitk.ReadImage(p)
        arr = sitk.GetArrayFromImage(img).astype(np.float32)
        z_dim, y_dim, x_dim = arr.shape
        y_index = y_dim // 2
        cent_raw = _norm(row.get("centroid", ""))
        c = _parse_centroid(cent_raw)
        if c is not None:
            if _is_index_like(c, img):
                y_index = _clamp_int(c[1], 0, y_dim - 1)
            else:
                try:
                    cidx = img.TransformPhysicalPointToContinuousIndex(c)
                    y_index = _clamp_int(cidx[1], 0, y_dim - 1)
                except Exception:
                    y_index = y_dim // 2
        sl = arr[:, y_index, :]
        if looks_like_hu(sl):
            return make_triwindow_rgb(sl)
        mm = (255.0 * (sl - sl.min()) / (np.ptp(sl) + 1e-8)).astype(np.uint8)
        return Image.fromarray(mm, mode="L").convert("RGB")
    else:
        return Image.open(p).convert("RGB")

# ---------- Dataset / Collator ----------
class CTLoRADataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)
        rows: List[int] = []
        for i, r in self.df.iterrows():
            p = image_path_from_row(r)
            if not p:
                continue
            try:
                _ = pil_from_row(r)
            except Exception:
                continue
            rows.append(i)
        if not rows:
            raise RuntimeError("No usable rows after validation (all failed to load).")
        random.shuffle(rows)
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        i = self.rows[idx]
        row = self.df.iloc[i]
        gt = parse_gt_row(row)
        pil = pil_from_row(row)
        lines = ["Findings: [omitted]"]
        if gt["stone"] is not None:
            lines.append(f"Stone detected: {'Yes' if gt['stone'] else 'No'}")
        if gt["loc"]:
            lines.append(f"Stone location: {gt['loc']}")
        if gt["size_y"] is not None:
            lines.append(f"SizeY (mm): {int(round(gt['size_y']))}")
        if gt["hydro"] is not None:
            lines.append(f"Hydronephrosis: {'yes' if gt['hydro'] else 'no'}")
        lines.append("Impression: [templated clinical summary]")
        return {
            "pil_image": pil,
            "user_text": "Please analyze the provided renal CT slice.",
            "assistant_text": "\n".join(lines),
            "row_index": i
        }

class MedGemmaCollator:
    def __init__(self, processor: Any, max_length: int = 2048):
        self.p = processor
        self.max = max_length

    def _enc(self, ex):
        if not isinstance(ex, dict):
            raise TypeError(f"Expected dict from dataset, got {type(ex)}")
        if "user_text" not in ex or "assistant_text" not in ex:
            raise KeyError(f"Missing keys in example: {sorted(ex.keys())}")
        ctx = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_TXT}]},
            {"role": "user", "content": [
                {"type": "text", "text": ex["user_text"]},
                {"type": "image", "image": ex["pil_image"]},
            ]},
        ]
        a = self.p.apply_chat_template(
            ctx, add_generation_prompt=True, tokenize=True,
            return_tensors="pt", return_dict=True
        )
        t = self.p(text=ex["assistant_text"], return_tensors="pt")
        ids = torch.cat([a["input_ids"],      t["input_ids"]],      dim=1)
        att = torch.cat([a["attention_mask"], t["attention_mask"]], dim=1)
        lab = torch.full_like(ids, IGNORE)
        lab[:, a["input_ids"].shape[1]:] = t["input_ids"]
        if ids.shape[1] > self.max:
            ids = ids[:, -self.max:]
            att = att[:, -self.max:]
            lab = lab[:, -self.max:]
        out = {
            "input_ids": ids.squeeze(0).to(torch.long),
            "attention_mask": att.squeeze(0).to(torch.long),
            "labels": lab.squeeze(0).to(torch.long),
        }
        if "pixel_values" in a:
            out["pixel_values"] = a["pixel_values"].squeeze(0).to(torch.float32)
        return out

    @staticmethod
    def _pad_stack(tensors: List[torch.Tensor], pad_value: int = 0, dtype: torch.dtype = torch.long) -> torch.Tensor:
        tensors = [t.to(dtype) for t in tensors]
        return pad_sequence(tensors, batch_first=True, padding_value=pad_value)

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not batch or not isinstance(batch, list):
            raise RuntimeError(f"Bad batch object: {type(batch)}")
        items = [self._enc(ex) for ex in batch]
        pad_id = getattr(self.p.tokenizer, "pad_token_id", 0)
        ids = [it["input_ids"] for it in items]
        att = [it["attention_mask"] for it in items]
        lab = [it["labels"] for it in items]
        input_ids      = self._pad_stack(ids, pad_value=pad_id, dtype=torch.long)
        attention_mask = self._pad_stack(att, pad_value=0,     dtype=torch.long)
        labels         = self._pad_stack(lab, pad_value=pad_id, dtype=torch.long)
        labels[labels == pad_id] = IGNORE
        out = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
        if "pixel_values" in items[0]:
            out["pixel_values"] = torch.stack([it["pixel_values"] for it in items], dim=0)
        return out

# ---------- Model ----------
def build_model_and_processor():
    m = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR, local_files_only=True, torch_dtype=torch.float32, low_cpu_mem_usage=True, trust_remote_code=True
    )
    p = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=True)
    m.config.use_cache = False
    if hasattr(m, "gradient_checkpointing_enable"):
        m.gradient_checkpointing_enable()
    for q in m.parameters():
        q.requires_grad = False
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj","k_proj","v_proj","o_proj"])
    m = get_peft_model(m, cfg)
    m.print_trainable_parameters()
    # Ensure generation pad token id exists (prevents warnings in generate)
    if getattr(p, "tokenizer", None) and getattr(p.tokenizer, "pad_token_id", None) is None:
        eos_id = getattr(p.tokenizer, "eos_token_id", None)
        if eos_id is not None:
            p.tokenizer.pad_token_id = eos_id
    return m, p

# ---------- Inference helpers ----------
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
    if was_training:
        model.train()
    return proc.tokenizer.decode(out[0][input_len:], skip_special_tokens=True)

# ---------- Metrics ----------
def score_one(pred: Dict[str,Any], gt: Dict[str,Any]) -> Dict[str, Optional[float]]:
    s: Dict[str, Optional[float]] = {}
    if gt["stone"] is None or pred["stone"] is None: s["stone"] = None
    else: s["stone"] = 1.0 if (pred["stone"] == gt["stone"]) else 0.0
    if gt["loc"]:
        p = pred.get("loc")
        s["loc"] = 0.0 if p is None else (1.0 if ((gt["loc"] in p) or (p in gt["loc"])) else 0.0)
    else:
        s["loc"] = None
    if gt["hydro"] is None or pred["hydro"] is None: s["hydro"] = None
    else: s["hydro"] = 1.0 if (pred["hydro"] == gt["hydro"]) else 0.0
    gy, py = gt.get("size_y"), pred.get("size_y")
    s["size_y_sqerr"] = None if (gy is None or py is None) else float(py - float(gy))**2
    return s

def aggregate(scores: List[Dict[str,Optional[float]]]) -> Dict[str,float]:
    out: Dict[str,float] = {}
    for k in ["stone","loc","hydro"]:
        vals = [v for v in (s[k] for s in scores) if v is not None]
        out[k+"_acc"] = (sum(vals)/len(vals)) if vals else float("nan")
    se_vals = [v for v in (s["size_y_sqerr"] for s in scores) if v is not None]
    if se_vals:
        mse = float(np.mean(se_vals))
        out["size_y_mse"]  = mse
        out["size_y_rmse"] = float(np.sqrt(mse))
        out["size_y_n"]    = float(len(se_vals))
    else:
        out["size_y_mse"] = float("nan")
        out["size_y_rmse"] = float("nan")
        out["size_y_n"] = 0.0
    return out

def confusion_from_records(records: List[Dict[str,Any]]) -> Dict[str, float]:
    tp=fp=tn=fn=0
    for r in records:
        g, p = r["gt_stone"], r["pred_stone"]
        if g is None or p is None: continue
        if g and p: tp += 1
        elif (not g) and (not p): tn += 1
        elif (not g) and p: fp += 1
        elif g and (not p): fn += 1
    total = tp+tn+fp+fn
    acc = (tp+tn)/total if total else float("nan")
    prec = tp/(tp+fp) if (tp+fp)>0 else float("nan")
    rec  = tp/(tp+fn) if (tp+fn)>0 else float("nan")
    f1   = 2*prec*rec/(prec+rec) if (prec>0 and rec>0) else float("nan")
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, total=total, accuracy=acc, precision=prec, recall=rec, f1=f1)

def _write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)

# ---------- Callbacks ----------
class RunStateCallback(TrainerCallback):
    def __init__(self, out_dir: str): self.out_dir = out_dir
    def on_epoch_end(self, args, state, control, **kwargs):
        _write_json(os.path.join(self.out_dir, "run_state.json"), {
            "status": "running",
            "epoch": float(state.epoch) if state.epoch is not None else None,
            "global_step": int(state.global_step),
            "max_steps": int(state.max_steps) if state.max_steps is not None else None,
        })

class ValImprovementCallback(TrainerCallback):
    """
    At the end of each epoch:
      * runs generative eval on the val set
      * computes stone/loc/hydro accuracies + size_y RMSE
      * logs them via trainer.log(...) so they appear in trainer_state.json
      * writes a JSON snapshot per epoch for inspection
    """
    def __init__(self, ds_val: Optional[CTLoRADataset], proc: Any, out_dir: str):
        self.ds_val = ds_val
        self.proc = proc
        self.out_dir = out_dir

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.ds_val is None or len(self.ds_val) == 0:
            return

        trainer = kwargs.get("trainer", None)
        model = kwargs.get("model", None)
        if trainer is None or model is None:
            return

        scores: List[Dict[str, Optional[float]]] = []

        for i in self.ds_val.rows:
            row = self.ds_val.df.iloc[i]
            gt = parse_gt_row(row)
            try:
                pil_img = pil_from_row(row)
            except Exception:
                continue
            pred_txt = generate_text(model, self.proc, pil_img, 150)
            pred = extract_pred(pred_txt)
            scores.append(score_one(pred, gt))

        summary = aggregate(scores)

        # Write per-epoch JSON summary for val
        epoch_val = state.epoch if state.epoch is not None else -1
        epoch_str = f"{epoch_val:.4f}".replace(".", "_")
        _write_json(os.path.join(self.out_dir, f"eval_val_epoch_{epoch_str}.json"), summary)

        # Prepare metrics for Trainer's history
        stone_acc = summary.get("stone_acc", float("nan"))
        loc_acc   = summary.get("loc_acc",   float("nan"))
        hydro_acc = summary.get("hydro_acc", float("nan"))
        rmse      = summary.get("size_y_rmse", float("nan"))

        # Optional overall score: higher = better (if metrics exist)
        if not math.isnan(stone_acc) and not math.isnan(rmse):
            overall = 0.7 * stone_acc + 0.3 * (1.0 / (1.0 + rmse))
        else:
            overall = float("nan")

        metrics = {
            "epoch": epoch_val,
            "eval_stone_acc": stone_acc,
            "eval_loc_acc": loc_acc,
            "eval_hydro_acc": hydro_acc,
            "eval_size_y_rmse": rmse,
            "eval_overall_score": overall,
        }

        trainer.log(metrics)

def choose_precision():
    if not torch.cuda.is_available():
        return dict(fp16=False, bf16=False)
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: True)():
        return dict(fp16=False, bf16=True)
    else:
        return dict(fp16=True, bf16=False)

def require_split_column(df: pd.DataFrame) -> None:
    if "split" not in df.columns:
        raise RuntimeError("CSV must include a 'split' column with values in {train,val,test}.")

def df_for_split(df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    return df[df["split"].astype(str).str.lower() == split_name.lower()].copy()

# ---------- Main ----------
def main():
    if os.path.isdir(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR, ignore_errors=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df_all = load_table(ANNOT_PATH)
    require_split_column(df_all)
    df_train = df_for_split(df_all, "train")
    df_val   = df_for_split(df_all, "val")
    df_test  = df_for_split(df_all, "test")

    ds_train = CTLoRADataset(df_train)
    ds_val   = CTLoRADataset(df_val)  if len(df_val)  > 0 else None
    ds_test  = CTLoRADataset(df_test) if len(df_test) > 0 else None

    def dump_used(ds, name):
        if ds is None: return
        pd.DataFrame(
            [{"row_index": i, "id": coalesce_id(ds.df.iloc[i])} for i in ds.rows]
        ).to_csv(os.path.join(OUTPUT_DIR, f"used_rows.{name}.csv"), index=False)

    dump_used(ds_train, "train")
    dump_used(ds_val,   "val")
    dump_used(ds_test,  "test")

    model, proc = build_model_and_processor()
    collator = MedGemmaCollator(proc, MAX_LEN)
    prec = choose_precision()

    has_val = (ds_val is not None) and (len(ds_val) > 0)

    try:
        args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=4,
            num_train_epochs=EPOCHS,
            learning_rate=LR,
            logging_steps=25,
            logging_dir=os.path.join(OUTPUT_DIR, "logs"),
            save_strategy="steps",
            save_steps=500,
            save_total_limit=3,
            eval_strategy=("epoch" if has_val else "no"),
            report_to="none",
            fp16=prec["fp16"],
            bf16=prec["bf16"],
            optim="adamw_torch",
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            dataloader_num_workers=0,
            remove_unused_columns=False,
            do_eval=has_val,
        )
    except TypeError:
        # Older HF fallback
        args = TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=4,
            num_train_epochs=EPOCHS,
            learning_rate=LR,
            logging_steps=25,
            logging_dir=os.path.join(OUTPUT_DIR, "logs"),
            save_strategy="steps",
            save_steps=500,
            save_total_limit=3,
            eval_strategy=("epoch" if has_val else "no"),
            report_to="none",
            fp16=prec["fp16"],
            bf16=prec["bf16"],
            optim="adamw_torch",
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            dataloader_num_workers=0,
            remove_unused_columns=False,
            do_eval=has_val,
        )

    callbacks = [RunStateCallback(OUTPUT_DIR)]
    if has_val:
        callbacks.append(ValImprovementCallback(ds_val, proc, OUTPUT_DIR))

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=(ds_val if has_val else None),
        data_collator=collator,
        callbacks=callbacks,
    )

    model.to(DEVICE)
    trainer.train()

    # ----------- Pre-eval sanity: show how many GT labels exist -----------
    if ds_test is None or len(ds_test) == 0:
        _write_json(os.path.join(OUTPUT_DIR, "eval_test_error.json"),
                    {"error": "No usable rows in test dataset for eval."})
        return

    gt_test = ds_test.df.loc[ds_test.rows].apply(parse_gt_row, axis=1, result_type="reduce")
    gt_df = pd.DataFrame(list(gt_test))
    print("GT counts (non-null) on test:", gt_df.notna().sum().to_dict())

    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        try: model.gradient_checkpointing_disable()
        except Exception: pass
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    scores = []
    records = []
    for i in ds_test.rows:
        row = ds_test.df.iloc[i]
        rid = coalesce_id(row)
        gt = parse_gt_row(row)
        pil_img = pil_from_row(row)
        with torch.no_grad():
            with dynamo_disabled():
                pred_txt = generate_text(model, proc, pil_img, 150)
        pred = extract_pred(pred_txt)
        scores.append(score_one(pred, gt))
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
    summary = aggregate(scores)
    with open(os.path.join(OUTPUT_DIR, "eval_summary.test.json"), "w") as f:
        json.dump(summary, f, indent=2)
    cm = confusion_from_records(records)
    with open(os.path.join(OUTPUT_DIR, "confusion_matrix.test.json"), "w") as f:
        json.dump(cm, f, indent=2)
    print("SUMMARY", summary)
    print("CONFUSION", cm)

if __name__ == "__main__":
    main()
