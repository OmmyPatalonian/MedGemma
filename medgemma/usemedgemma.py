import os
import numpy as np
import pandas as pd
from PIL import Image
import SimpleITK as sitk
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from google.cloud import bigquery

# --- Setup ---
MODEL_DIR = "/home/loganj2/arcus/project/src/medgemma/medgemma-4b-it-local"
JPEG_DIR = "jpg"
os.makedirs(JPEG_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
MAX_TOKENS = 150
print("Using device:", device)

# --- Load model ---
model = AutoModelForImageTextToText.from_pretrained(
    pretrained_model_name_or_path=MODEL_DIR,
    torch_dtype=torch.float32,
    device_map=None,
    local_files_only=True,
    low_cpu_mem_usage=True
).to(device)

processor = AutoProcessor.from_pretrained(
    pretrained_model_name_or_path=MODEL_DIR,
    local_files_only=True
)

# --- Prompt builder ---
def create_prompt(img):
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "You are a radiologist writing a medical report. Remember that bright/hyperattenuating areas in the kidneys typically indicate kidney stones or calcifications."}]
        },
        {
            "role": "user", 
            "content": [
                {"type": "text", "text": "Analyze this CT scan and provide a medical report in the following format:\n\nFindings:\n[Describe what you observe in the scan]\n\nImpression:\n[Provide your clinical interpretation and diagnosis]"},
                {"type": "image", "image": img},
            ]
        }
    ]

# --- Run MedGemma from image path ---
def run_medgemma(img_path, label):
    img = Image.open(img_path).convert("RGB")
    messages = create_prompt(img)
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
            pad_token_id=processor.tokenizer.eos_token_id
        )
        result_ids = output[0][input_len:]

    decoded = processor.decode(result_ids, skip_special_tokens=True)
    print(f"\n--- MedGemma Output ({label}) ---\n{decoded.strip()}\n{'-' * 40}")

# --- Run MedGemma from PIL image directly ---
def run_medgemma_direct(pil_img, label):
    img = pil_img.convert("RGB")
    messages = create_prompt(img)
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
            pad_token_id=processor.tokenizer.eos_token_id
        )
        result_ids = output[0][input_len:]

    decoded = processor.decode(result_ids, skip_special_tokens=True)
    print(f"\n--- MedGemma Output (Direct PIL - {label}) ---\n{decoded.strip()}\n{'-' * 40}")

# --- Load metadata ---
client = bigquery.Client(project='scit507-kidney-e2446809')
query = """SELECT * FROM lab.new_stone_measurement"""
resultsdf = client.query(query).result().to_dataframe()
resultsdf['study_id_prefix'] = resultsdf['study_id'].str.split('_').str[0]
resultsdf = resultsdf[~resultsdf['centroid'].isin(['0', 'No Stone Detected'])]
resultsdf['z axis'] = resultsdf['centroid'].apply(lambda x: round(float(str(x).split(',')[-1])))

directory_path = "/mnt/arcus/lab/project/src/updatedsept/data_for_testing_stash"
gz_files = [f for f in os.listdir(directory_path) if f.endswith('.gz')]
df = pd.DataFrame({'file': gz_files})
df['filepath'] = df['file'].apply(lambda x: os.path.join(directory_path, x))
df = df[~df['file'].str.contains(r'kidney|smart', case=False, na=False)].copy()
df['study_id'] = df['file'].str.replace('.nii.gz', '', regex=False)

merged_df = pd.merge(resultsdf, df, on='study_id')
merged_df1 = merged_df[(merged_df['study_id'] == '101-0004_Pre') & (merged_df['number_of_voxels'] == 154)].copy()

# --- Process slice ---
for idx, row in merged_df1.iterrows():
    print(f"\nProcessing {row['study_id']}...")

    image = sitk.ReadImage(row['filepath'])
    array = sitk.GetArrayFromImage(image)
    coords = [float(c.strip()) for c in row['centroid'].split(',')]
    index = image.TransformPhysicalPointToIndex(tuple(coords))
    z_index = index[2]

    if not (0 <= z_index < array.shape[0]):
        print(f"Invalid Z index: {z_index}")
        continue

    slice_2d = array[z_index, :, :]

    # --- Create 3 versions ---
    raw_uint8 = np.clip(slice_2d, 0, 255).astype(np.uint8)
    minmax_norm = ((slice_2d - slice_2d.min()) / (slice_2d.ptp() + 1e-8) * 255).astype(np.uint8)
    fullrange = (255 * (slice_2d - np.min(slice_2d)) / (np.ptp(slice_2d) + 1e-8)).astype(np.uint8)

    raw_pil = Image.fromarray(raw_uint8).convert("L")
    minmax_pil = Image.fromarray(minmax_norm).convert("L")
    fullrange_pil = Image.fromarray(fullrange).convert("L")

    # --- Save to JPEG and run ---
    raw_path = os.path.join(JPEG_DIR, f"{row['study_id']}_raw.jpg")
    raw_pil.save(raw_path)
    Image.open(raw_path).close()
    run_medgemma(raw_path, "Raw uint8 (clipped)")

    minmax_path = os.path.join(JPEG_DIR, f"{row['study_id']}_minmax.jpg")
    minmax_pil.save(minmax_path)
    Image.open(minmax_path).close()
    run_medgemma(minmax_path, "Min-max Normalized")

    fullrange_path = os.path.join(JPEG_DIR, f"{row['study_id']}_fullrange.jpg")
    fullrange_pil.save(fullrange_path)
    Image.open(fullrange_path).close()
    run_medgemma(fullrange_path, "Full Image Range Normalized")

    # --- Direct PIL (no save) ---
    run_medgemma_direct(raw_pil, "Raw uint8 (clipped)")
    run_medgemma_direct(minmax_pil, "Min-max Normalized")
    run_medgemma_direct(fullrange_pil, "Full Image Range Normalized")

    break  # Just do one study
