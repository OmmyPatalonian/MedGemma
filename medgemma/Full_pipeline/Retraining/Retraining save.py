import os, re, math, random, json
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
import SimpleITK as sitk
from PIL import Image
import torch
import glob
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

MODEL_DIR = "/mnt/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
IMAGE_DIR  = "/mnt/arcus/lab/project/src/updatedsept/medgemma"
ANNOT_PATH = "/mnt/arcus/project/src/medgemma/Full_pipeline/combined_reports_random.csv"
OUTPUT_DIR = "/mnt/arcus/lab/project/src/medgemma/Full_pipeline/medgemma_lora_ckpts"

BATCH_SIZE = 1
EPOCHS     = 3
LR         = 3e-5
MAX_LEN    = 2048
SIZE_TOL   = 2.0
SYSTEM_TXT = ("You are a radiologist writing a concise CT abdomen report. "
              "Bright/hyperattenuating foci in the kidneys usually represent stones.")
IGNORE     = -100
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

SOFT_WL, SOFT_WW   = 40, 400
BONE_WL, BONE_WW   = 300, 1500
STONE_WL, STONE_WW = 400, 1600

NUM_RE      = re.compile(r"[-+]?\d*\.?\d+")
SPLIT_RE    = re.compile(r"\s*[│|?]\s*")
CLEAN_COLON = re.compile(r"\s*:\s*")
YES_RE      = re.compile(r"\byes\b", re.I)
NO_RE       = re.compile(r"\bno\b", re.I)
UNK_RE      = re.compile(r"\bunknown\b", re.I)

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

def parse_gt_primary_from_columns(row: pd.Series) -> Dict[str, Any]:
    stone_field = _norm(row.get("stone detet", ""))
    stone = parse_bool_free(stone_field)
    if stone is None:
        gt_raw = _norm(row.get("Groundtruth", ""))
        if gt_raw:
            f = split_fields(gt_raw)
            stone = parse_bool_free(f.get("stone detected", ""))
    loc = _clean_loc(row.get("Location", ""))
    if not loc:
        gt_raw = _norm(row.get("Groundtruth", ""))
        if gt_raw:
            f = split_fields(gt_raw)
            loc = _clean_loc(f.get("location", ""))
    size_y = None
    ellip = _norm(row.get("equivalent_ellipsoid_diameter_mm", ""))
    nums = _nums_in(ellip)
    if len(nums) >= 2:
        size_y = nums[1]
    else:
        for key in ["Measure.1", "Measure 1", "Measure_1", "Measure1"]:
            try:
                val = row[key]
                if pd.notna(val):
                    size_y = float(val)
                    break
            except Exception:
                pass
        if size_y is None:
            gt_raw = _norm(row.get("Groundtruth", ""))
            if gt_raw:
                f = split_fields(gt_raw)
                gtn = _nums_in(f.get("size", "") or f.get("size (mm)", ""))
                if len(gtn) >= 2:
                    size_y = gtn[1]
    hydro_txt = _norm(row.get("hydroureteronephrosis or hydronephrosis", ""))
    hydro = parse_bool_free(hydro_txt)
    if hydro is None:
        gt_raw = _norm(row.get("Groundtruth", ""))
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
        cent = _norm(row.get("centroid", ""))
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
    return pd.read_excel(p) if p.lower().endswith(".xlsx") else pd.read_csv(p)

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
    return m, p

SIZEY_RE = re.compile(r"\bSizeY\s*\(mm\)\s*:\s*([0-9]+)", re.I)
STONE_RE = re.compile(r"\bStone detected\s*:\s*(yes|no)\b", re.I)
LOC_RE   = re.compile(r"\bStone location\s*:\s*([^\n\r]+)", re.I)
HYDRO_RE = re.compile(r"\bHydronephrosis\s*:\s*(yes|no)\b", re.I)

def extract_pred(txt: str) -> Dict[str,Any]:
    d = {}
    m = SIZEY_RE.search(txt); d["size_y"] = int(m.group(1)) if m else None
    m = STONE_RE.search(txt); d["stone"]  = (m.group(1).lower()=="yes") if m else None
    m = LOC_RE.search(txt);   d["loc"]    = _norm(m.group(1)).lower() if m else None
    if d.get("loc") in ["none","non","n/a","na","", "unknown"]: d["loc"] = ""
    m = HYDRO_RE.search(txt); d["hydro"]  = (m.group(1).lower()=="yes") if m else None
    return d

def generate_text(model, proc, pil_img: Image.Image, max_new_tokens=150) -> str:
    msgs = [
        {"role":"system","content":[{"type":"text","text":SYSTEM_TXT}]},
        {"role":"user","content":[
            {"type":"text","text":"Please analyze the provided renal CT slice."},
            {"type":"image","image":pil_img}
        ]}
    ]
    with torch.inference_mode():
        enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_tensors="pt", return_dict=True).to(DEVICE)
        il = enc["input_ids"].shape[-1]
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=getattr(proc.tokenizer,"eos_token_id",0))
        return proc.decode(out[0][il:], skip_special_tokens=True)

def score_one(pred: Dict[str,Any], gt: Dict[str,Any]) -> Dict[str, Optional[bool]]:
    s = {}
    s["stone"] = (pred["stone"] == gt["stone"]) if gt["stone"] is not None else None
    if gt["loc"]:
        p = pred["loc"]; s["loc"] = False if p is None else ((gt["loc"] in p) or (p in gt["loc"]))
    else:
        s["loc"] = None
    s["hydro"] = (pred["hydro"] == gt["hydro"]) if gt["hydro"] is not None else None
    if (gt["size_y"] is not None) and (pred["size_y"] is not None):
        s["size_y"] = abs(pred["size_y"] - round(gt["size_y"])) <= SIZE_TOL
    else:
        s["size_y"] = None
    return s

def aggregate(scores: List[Dict[str,Optional[bool]]]) -> Dict[str,float]:
    out = {}
    for k in ["stone","loc","hydro","size_y"]:
        vals = [v for v in (s[k] for s in scores) if v is not None]
        out[k+"_acc"] = (sum(1 for v in vals if v)/len(vals)) if vals else float("nan")
    return out

def _write_json(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        json.dump(obj, f, indent=2)

class RunStateCallback(TrainerCallback):
    def __init__(self, out_dir: str): self.out_dir = out_dir
    def on_epoch_end(self, args, state, control, **kwargs):
        _write_json(os.path.join(self.out_dir, "run_state.json"), {
            "status": "running",
            "epoch": float(state.epoch) if state.epoch is not None else None,
            "global_step": int(state.global_step),
            "max_steps": int(state.max_steps) if state.max_steps is not None else None,
        })

def choose_precision():
    if not torch.cuda.is_available():
        return dict(fp16=False, bf16=False)
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: True)():
        return dict(fp16=False, bf16=True)
    else:
        return dict(fp16=True, bf16=False)

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = load_table(ANNOT_PATH)
    ds = CTLoRADataset(df)
    pd.DataFrame(
        [{"row_index": i, "id": coalesce_id(df.iloc[i])} for i in ds.rows]
    ).to_csv(os.path.join(OUTPUT_DIR, "used_rows.csv"), index=False)
    if len(ds) == 0:
        _write_json(os.path.join(OUTPUT_DIR, "error.json"), {"error": "No usable rows (no images found)."})
        raise RuntimeError("No usable rows")
    model, proc = build_model_and_processor()
    collator = MedGemmaCollator(proc, MAX_LEN)
    prec = choose_precision()
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        logging_steps=25,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        save_strategy="steps",
        save_steps=500,
        save_total_limit=3,
        report_to="none",
        fp16=prec["fp16"],
        bf16=prec["bf16"],
        optim="adamw_torch",
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        dataloader_num_workers=0,
        remove_unused_columns=False
    )
    _write_json(os.path.join(OUTPUT_DIR, "run_state.json"), {"status": "starting"})
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
        callbacks=[RunStateCallback(OUTPUT_DIR)]
    )
    try:
        trainer.train()
        model.save_pretrained(os.path.join(OUTPUT_DIR, "lora"))
        try:
            model.to(DEVICE)
            sample_idx = random.sample(range(len(ds)), k=min(20, len(ds)))
            scores = []
            for si in sample_idx:
                i = ds.rows[si]
                row = df.iloc[i]
                gt = parse_gt_row(row)
                pil_img = pil_from_row(row)
                pred_txt = generate_text(model, proc, pil_img, 150)
                scores.append(score_one(extract_pred(pred_txt), gt))
            summary = aggregate(scores)
            with open(os.path.join(OUTPUT_DIR, "eval_summary.json"), "w") as f:
                json.dump(summary, f, indent=2)
            print("Eval:", summary)
        except Exception as e_eval:
            _write_json(os.path.join(OUTPUT_DIR, "eval_error.json"), {"error": str(e_eval)})
        _write_json(os.path.join(OUTPUT_DIR, "run_state.json"), {"status": "finished"})
    except Exception as e:
        _write_json(os.path.join(OUTPUT_DIR, "error.json"), {"error": str(e)})
        _write_json(os.path.join(OUTPUT_DIR, "run_state.json"), {"status": "failed"})
        raise

if __name__ == "__main__":
    main()
