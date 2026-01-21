import pandas as pd
from google.cloud import bigquery
import os
import SimpleITK as sitk
from PIL import Image
import numpy as np
import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

# Enable TF32 for faster matrix multiplies on Ampere+ GPUs
torch.set_float32_matmul_precision('high')

# Local model directory path
MODEL_DIR = "/home/loganj2/arcus/project/src/medgemma/medgemma-4b-it-local"
MAX_TOKENS = 150
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load MedGemma model and processor from local disk
model = AutoModelForImageTextToText.from_pretrained(
    pretrained_model_name_or_path=MODEL_DIR,
    torch_dtype=torch.float16,
    device_map="auto",
    local_files_only=True  # <-- ensures no internet is used
)


processor = AutoProcessor.from_pretrained(
    pretrained_model_name_or_path=MODEL_DIR,
    local_files_only=True
)


# BigQuery pull
client = bigquery.Client(project='scit507-kidney-e2446809')
query = """SELECT * FROM lab.new_stone_measurement"""
resultsdf = client.query(query).result().to_dataframe()
resultsdf['study_id_prefix'] = resultsdf['study_id'].str.split('_').str[0]
resultsdf = resultsdf[~resultsdf['centroid'].isin(['0', 'No Stone Detected'])]
resultsdf['z axis'] = resultsdf['centroid'].apply(lambda x: round(float(str(x).split(',')[-1])))

# File filtering
directory_path = "/mnt/arcus/lab/project/src/updatedsept/data_for_testing_stash"
gz_files = [f for f in os.listdir(directory_path) if f.endswith('.gz')]
df = pd.DataFrame({'file': gz_files})
df['filepath'] = df['file'].apply(lambda x: os.path.join(directory_path, x))
df = df[~df['file'].str.contains(r'kidney|smart', case=False, na=False)].copy()
df['study_id'] = df['file'].str.replace('.nii.gz', '', regex=False)

# Merge and filter
merged_df = pd.merge(resultsdf, df, on='study_id')
merged_df1 = merged_df[(merged_df['study_id'] == '101-0004_Pre') & (merged_df['number_of_voxels'] == 154)].copy()

def convert_array_to_image(arr):
    normalized = (255 * (arr - np.min(arr)) / (np.ptp(arr) + 1e-8)).astype(np.uint8)
    return Image.fromarray(normalized, mode="L")

def create_prompt(img):
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are a radiologist writing a concise CT abdomen report. "
                        "Bright/hyperattenuating foci in the kidneys usually represent stones or calcifications. "
                        "Use radiology terminology and include stone details when present."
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
                        "Stone Location:\n"
                        "[upper pole / mid pole / lower pole / collecting system / ureter / None]\n\n"
                        "Measurement:\n"
                        "[largest dimension in mm (e.g., 6 mm) or N/A]\n\n"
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
            pad_token_id=processor.tokenizer.eos_token_id
        )
        result_ids = output[0][input_len:]

    return processor.decode(result_ids, skip_special_tokens=True)


def convert_to_uint8(arr):
    arr = np.clip(arr, 0, 255)  # limit dynamic range
    return arr.astype(np.uint8)


# Run inference
for idx, row in merged_df1.iterrows():
    try:
        print(f"\nProcessing row {idx} — Study ID: {row['study_id']}")
        image = sitk.ReadImage(row['filepath'])
        array = sitk.GetArrayFromImage(image)

        coords = [float(c.strip()) for c in str(row['centroid']).split(',')]
        index = image.TransformPhysicalPointToIndex(tuple(coords))
        z_index = index[2]

        if not (0 <= z_index < array.shape[0]):
            print(f"Invalid z-index: {z_index} (out of bounds)")
            merged_df1.at[idx, 'medgemma_output'] = "Invalid z-index"
            continue

        slice_2d = array[z_index, :, :]
        
        pil_img = Image.fromarray(convert_to_uint8(slice_2d))


        messages = create_prompt(pil_img)
        print(f"Running MedGemma inference for Z={z_index}...")
        result = generate_analysis(model, processor, messages, device)

        print("MedGemma Output:\n", result.strip())
        merged_df1.at[idx, 'medgemma_output'] = result.strip()

    except Exception as e:
        print(f"Error during MedGemma processing for {row['study_id']}: {e}")
        merged_df1.at[idx, 'medgemma_output'] = f"Error: {e}"

# Save results
merged_df1.to_csv('/mnt/arcus/lab/project/src/medgemma/testresults.csv', index=False)
