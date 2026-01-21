#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# ===========================
# Offline Med-Gemma Inference
# ===========================

import os
import re
import torch
import numpy as np
import pandas as pd
import SimpleITK as sitk
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

# --------- OFFLINE MODE (NO NETWORK CALLS) ---------
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# --------- PATHS / INPUTS ---------
CSV_PATH = "/mnt/arcus/lab/project/src/medgemma/Full_pipeline/stones_for_medgemma.csv"
IMAGE_DIR = "/mnt/arcus/lab/project/src/updatedsept/medgemma"

# Your full local clone/snapshot of google/medgemma-4b-it (weights + configs)
MODEL_DIR = "/home/loganj2/arcus/project/src/medgemma/medgemma-4b-it-local"

OUT_CSV = "/mnt/arcus/lab/project/src/medgemma/Full_pipeline/medgemmaout_withHydro.csv"

# --------- GENERATION SETTINGS ---------
MAX_TOKENS = 150

# --------- SANITY CHECK LOCAL MODEL CONTENTS ---------
_required = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    # tokenizers may be tokenizer.json or spiece.model etc.; we won't hard-fail on those
]
_missing = [p for p in _required if not os.path.exists(os.path.join(MODEL_DIR, p))]
if _missing:
    raise FileNotFoundError(
        f"Local model folder appears incomplete; missing: {_missing}\n"
        f"Expected files under: {MODEL_DIR}"
    )

# --------- DEVICE / DTYPE ---------
device = "cuda" if torch.cuda.is_available() else "cpu"
try_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8
dtype = torch.bfloat16 if try_bf16 else torch.float32
print(f"Using device: {device} | dtype: {dtype}")

# --------- LOAD MODEL & PROCESSOR LOCALLY ---------
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_DIR,
    torch_dtype=dtype,
    device_map=None,
    low_cpu_mem_usage=True,
    local_files_only=True,   # <- offline
    trust_remote_code=True   # <- allows custom classes from the local folder
).to(device)

processor = AutoProcessor.from_pretrained(
    MODEL_DIR,
    local_files_only=True,
    trust_remote_code=True
)

# A safe pad token id for generation
pad_id = getattr(processor.tokenizer, "pad_token_id", None)
if pad_id is None:
    pad_id = getattr(processor.tokenizer, "eos_token_id", None)
if pad_id is None:
    pad_id = 0  # last resort

# ====================================================
#                 YOUR ORIGINAL PIPELINE
# ====================================================

# Load results input
resultsdf = pd.read_csv(CSV_PATH)

# List .gz images in directory (no masks yet)
gz_files = [f for f in os.listdir(IMAGE_DIR) if f.endswith(".gz")]
df = pd.DataFrame({"file": gz_files})
df["filepath"] = df["file"].apply(lambda x: os.path.join(IMAGE_DIR, x))

# Drop any files that look like masks (kidney/smart)
mask = df["file"].str.contains(r"kidney|smart", case=False, na=False)
df1 = df[~mask].copy()

# Add study_id from filename
df1["study_id"] = df1["file"].str.replace(".nii.gz", "", regex=False)

# Merge with your existing CSV (has study_id, centroid, laterality, etc.)
merged_df = pd.merge(resultsdf, df1, on="study_id")
merged_df1 = merged_df[["study_id", "centroid", "laterality", "file", "filepath"]].copy()
merged_df1 = merged_df1  # keep as in your original code

# --- helpers ---
def mask_path_from_image_path(img_path: str) -> str:
    """
    Given /path/foo.nii.gz or /path/foo.nii, return /path/foo_kidney.nii.gz (or .nii).
    """
    base = os.path.basename(img_path)
    root, ext = os.path.splitext(base)         # ("foo.nii", ".gz") OR ("foo", ".nii")
    if root.endswith(".nii"):                  # handle .nii.gz
        root2, ext2 = os.path.splitext(root)   # ("foo", ".nii")
        return os.path.join(os.path.dirname(img_path), f"{root2}_kidney{ext2}{ext}")
    else:
        return os.path.join(os.path.dirname(img_path), f"{root}_kidney{ext}")

def read_mask_as_label(mask_path: str) -> sitk.Image:
    """
    Read the mask and convert to labeled CC image (1..K).
    If already labeled, binarize then relabel for consistency.
    """
    m = sitk.ReadImage(mask_path)
    fg = sitk.Cast(m > 0, sitk.sitkUInt8)
    cc = sitk.ConnectedComponent(fg)
    rel = sitk.RelabelComponent(cc, sortByObjectSize=True)
    return rel

def left_right_labels(label_img: sitk.Image):
    """
    Return (left_id, right_id) based on physical X centroid (LPS):
    smaller X → patient's RIGHT; larger X → LEFT.
    """
    lss = sitk.LabelShapeStatisticsImageFilter()
    lss.Execute(label_img)
    labs = list(lss.GetLabels())
    if len(labs) < 1:
        return (None, None)
    if len(labs) == 1:
        x = lss.GetCentroid(labs[0])[0]
        return (labs[0], None) if x > 0 else (None, labs[0])
    labs_sorted = sorted(labs, key=lambda L: lss.GetCentroid(L)[0])
    right_id = labs_sorted[0]
    left_id  = labs_sorted[-1]
    return (left_id, right_id)

def laterality_to_label(label_img: sitk.Image, laterality: str) -> sitk.Image:
    """
    Pick laterality ('left' or 'right') from labeled kidney mask and return binary mask.
    """
    left_id, right_id = left_right_labels(label_img)
    target = None
    lat = (laterality or "").strip().lower()
    if lat.startswith("l"):
        target = left_id
    elif lat.startswith("r"):
        target = right_id
    if target is None:
        return sitk.Cast(label_img * 0, sitk.sitkUInt8)
    return sitk.Cast(label_img == target, sitk.sitkUInt8)

def largest_slice_index(binary_mask: sitk.Image):
    """
    Axial slice (z index) with largest mask area. Returns (z_idx, voxels_in_slice, area_mm2).
    """
    arr = sitk.GetArrayFromImage(binary_mask)  # [z, y, x]
    arr = (arr > 0).astype(np.uint8)
    if arr.ndim != 3 or arr.size == 0 or arr.sum() == 0:
        return (None, 0, 0.0)

    per_slice_vox = arr.sum(axis=(1, 2))  # counts per z
    z_idx = int(np.argmax(per_slice_vox))
    voxels = int(per_slice_vox[z_idx])

    sx, sy = binary_mask.GetSpacing()[0:2]  # spacing=(x,y,z), voxel area= sx*sy
    area_mm2 = float(voxels * (sx * sy))
    return (z_idx, voxels, area_mm2)

def compute_largest_slice_per_row(row):
    try:
        img_path = row["filepath"]
        lat = row["laterality"]
        mpath = mask_path_from_image_path(img_path)

        label_img = read_mask_as_label(mpath)
        side_mask = laterality_to_label(label_img, lat)

        z_idx, voxels, area = largest_slice_index(side_mask)
        return pd.Series({
            "mask_path": mpath,
            "largest_slice_idx_axial": z_idx,
            "largest_slice_voxels": voxels,
            "largest_slice_area_mm2": area
        })
    except Exception as e:
        return pd.Series({
            "mask_path": np.nan,
            "largest_slice_idx_axial": np.nan,
            "largest_slice_voxels": np.nan,
            "largest_slice_area_mm2": np.nan,
            "error": str(e)
        })

# Compute fallback axial index from masks
results = merged_df1.apply(compute_largest_slice_per_row, axis=1)
merged_out = pd.concat([merged_df1, results], axis=1)

def convert_array_to_image(arr: np.ndarray) -> Image.Image:
    """Normalize and convert NumPy 2D array to PIL grayscale image."""
    arr = arr.astype(np.float32)
    denom = np.ptp(arr)
    normalized = (255.0 * (arr - np.min(arr)) / (denom + 1e-8)).astype(np.uint8)
    return Image.fromarray(normalized, mode="L")

def create_prompt(img: Image.Image):
    """
    Chat-style prompt expected by Med-Gemma processors with inline image.
    """
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a radiologist writing a concise CT abdomen report. "
                        "Bright/hyperattenuating foci in the kidneys usually represent stones or calcifications. "
                        "Use radiology terminology and include stone details when present. "
                        "If there is not a Stone present indicate No Stone Detected."
                        "Also assess for hydronephrosis"
                    )
                }
            ]
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Analyze this CT scan and return your report in exactly this layout:\n\n"
                        "Findings:\n"
                        "[Briefly describe relevant renal and adjacent structures.]\n\n"
                        "If there is not a Stone present indicate No Stone Detected\n\n"
                        "Stone Location: Only Provide one Stone Location. For example: "
                        "[superior pole, upper pole, mid pole, lower pole, renal pole, collecting system, ureter, None]\n\n"
                        "Measurement: [The Three Stone measurments in mm or N/A if Stone is not present]\n\n"
                        "Hydronephrosis yes or no: [yes, no]\n\n"
                        "Impression:\n"
                        "[One-sentence clinical interpretation and next-step recommendation.]"
                    )
                },
                {"type": "image", "image": img},
            ]
        }
    ]

def generate_analysis(model, processor, messages, device):
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(device)

    input_len = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            do_sample=False,
            pad_token_id=pad_id
        )
        result_ids = output[0][input_len:]

    return processor.decode(result_ids, skip_special_tokens=True)

# Use exactly your original flow (keep the .head(1) after mask computation)
merged_df1 = merged_out

if "medgemma_output" not in merged_df1.columns:
    merged_df1.loc[:, "medgemma_output"] = None

for idx, row in merged_df1.iterrows():
    try:
        print(f"\nProcessing row {idx} — Study ID: {row['study_id']}")
        image = sitk.ReadImage(row["filepath"])
        array = sitk.GetArrayFromImage(image)  # [z, y, x]

        # Choose slice index
        if str(row["centroid"]).strip() != "No Stone Detected":
            # Parse centroid "x, y, z"
            coords = [float(c.strip()) for c in str(row["centroid"]).split(",")]
            index = image.TransformPhysicalPointToIndex(tuple(coords))  # (i, j, k)
            z_index = index[1]  # <-- kept as in your code ("coronal index" comment)
        else:
            # Fallback to largest axial slice from mask
            try:
                z_ax = int(row["largest_slice_idx_axial"])
            except Exception:
                raise ValueError("`largest_slice_idx_axial` is missing or not an integer for fallback.")
            # Keep your original behavior equivalence:
            # index = (0, z_ax, 0); z_index = index[1]
            z_index = z_ax

        if not (0 <= z_index < array.shape[0]):
            print(f"Invalid z-index: {z_index} (out of bounds for array shape {array.shape})")
            merged_df1.loc[idx, "medgemma_output"] = "Invalid z-index"
            continue

        slice_2d = array[z_index, :, :]  # using first axis as in your original code
        pil_img = convert_array_to_image(slice_2d)

        messages = create_prompt(pil_img)
        print(f"Running MedGemma inference for slice index={z_index}…")
        result = generate_analysis(model, processor, messages, device)

        print("MedGemma Output:\n", result.strip())
        merged_df1.loc[idx, "medgemma_output"] = result

    except Exception as e:
        print(f"Error during MedGemma processing for {row['study_id']}: {e}")
        merged_df1.loc[idx, "medgemma_output"] = f"Error: {e}"

# Save outputs
merged_df1.to_csv(OUT_CSV, index=False)
print(f"\nSaved results to: {OUT_CSV}")
