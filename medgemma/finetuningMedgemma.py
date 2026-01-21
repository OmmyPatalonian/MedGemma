import sys
import os
import sys
import time
import signal
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from collections import defaultdict
try:
    import importlib_metadata
except ImportError:
    import importlib.metadata as importlib_metadata
sys.modules['importlib_metadata'] = importlib_metadata


_orig_entry_points = getattr(importlib_metadata, "entry_points", None)

def _compat_entry_points(*args, **kwargs):
    """
    Works for both:
      - torch: entry_points().get('torch.backends', ())
      - accelerate/new libs: entry_points(group='something')
    """
    if _orig_entry_points is None:
        return {}

    eps = _orig_entry_points(*args, **kwargs)

    # New-style: returns an EntryPoints object (iterable) with .select()
    try:
        iterable = list(eps)
    except TypeError:
        # Old dict style already
        return eps

    by_group = defaultdict(list)
    for ep in iterable:
        g = getattr(ep, "group", None)
        if g is not None:
            by_group[g].append(ep)

    # If caller passed group=..., honor it
    grp = kwargs.get("group")
    if grp is not None:
        return by_group.get(grp, [])

    # Torch expects a dict-like with .get()
    class _EPDict(dict):
        def get(self, k, default=None):
            return super().get(k, default)

    return _EPDict(by_group)

if _orig_entry_points is not None:
    importlib_metadata.entry_points = _compat_entry_points
    sys.modules['importlib_metadata'].entry_points = _compat_entry_points



from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

# LLaVA‑specific imports
from llava.data.multimodal_dataset import MultimodalDataset
from llava.data.llava_data_collator import LlavaDataCollator

MODEL_DIR     = "/home/loganj2/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
CT_FOLDER     = "jpg"
ANNOT_FILE    = "ct_reports.json"  ## LLaVA-format annotations
OUTPUT_DIR    = "training_outputs"  ## folder for all logs and checkpoints
MAX_TOKENS    = 150
BATCH_SIZE    = 1
EPOCHS        = 10
LEARNING_RATE = 3e-5


def handle_interrupt(sig, frame):
    print('\nInterrupted by user')  ## DEBUG: signal caught
    sys.exit(0)


def load_image(path):  ## input is the filesystem path to a JPEG and outputs a numpy array and a PIL img
    print(f"## DEBUG: loading image from {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = Image.open(path).convert("RGB")  ## Ensure RGB
    pixels = np.array(img, dtype=np.uint16)  ## Load as uint16
    return pixels, img


def convert_array_to_image(arr):  ## sanity check
    print("## DEBUG: converting array to image")
    if arr.dtype != np.uint8:
        norm = (
            255 * (arr - arr.min()) / (arr.ptp() + 1e-8)
        ).astype(np.uint8)  ## Normalize
    else:
        norm = arr
    if norm.ndim == 2:
        return Image.fromarray(norm, mode="L")
    if norm.ndim == 3 and norm.shape[2] == 3:
        return Image.fromarray(norm, mode="RGB")
    raise ValueError("Invalid array shape")


def setup_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")  ## DEBUG: device chosen
    if device == "cpu":
        print("Warning: CPU inference will be slow")
    return torch.device(device)


def get_ct_files():  # finds JPEGs, iterates over them
    print(f"## DEBUG: scanning folder {CT_FOLDER} for images")
    patterns = [
        os.path.join(CT_FOLDER, "*.jpg"),
        os.path.join(CT_FOLDER, "*.jpeg"),
        os.path.join(CT_FOLDER, "*.JPG"),
        os.path.join(CT_FOLDER, "*.JPEG"),
    ]
    files = set()
    for p in patterns:
        found = glob.glob(p)
        print(f"## DEBUG: pattern {p} matched {len(found)} files")
        files.update(found)
    sorted_files = sorted(files)
    print(f"## DEBUG: total {len(sorted_files)} images found")
    return sorted_files


def load_model_components():  # loads model and tokenizer
    print("## DEBUG: loading model and processor from", MODEL_DIR)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.float32,
        device_map=None,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_DIR,
        local_files_only=True,
    )
    print("## DEBUG: model and processor loaded")
    return model, processor


def create_prompt(img):
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a radiologist writing a medical report. Remember that bright/hyperattenuating areas in the kidneys typically indicate kidney stones or calcifications.",
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Analyze this CT scan and provide a medical report in the following format:\n\nFindings:\n[Describe what you observe in the scan]\n\nImpression:\n[Provide your clinical interpretation and diagnosis]",
                },
                {"type": "image", "image": img},
            ],
        },
    ]


def generate_analysis(model, processor, messages, device):
    print("## DEBUG: tokenizing inputs")
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    inp_len = inputs["input_ids"].shape[-1]
    print(f"## DEBUG: generating with max_new_tokens={MAX_TOKENS}")
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_TOKENS,
            do_sample=False,
            pad_token_id=processor.tokenizer.eos_token_id,
        )
    print("## DEBUG: generation complete")
    return processor.decode(out[0][inp_len:], skip_special_tokens=True)


def train():
    print("## DEBUG: starting training")
    signal.signal(signal.SIGINT, handle_interrupt)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = setup_device()
    model, processor = load_model_components()
    model.to(device)

    print("## DEBUG: freezing base model parameters")
    for p in model.parameters():
        p.requires_grad = False

    print("## DEBUG: configuring LoRA adapters")
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)

    print("## DEBUG: loading dataset")
    train_ds = MultimodalDataset(
        annotation_file=ANNOT_FILE, processor=processor, template="llava_chat"
    )
    print(f"## DEBUG: dataset size = {len(train_ds)} examples")
    collator = LlavaDataCollator(
        tokenizer=processor.tokenizer, pad_to_multiple_of=8
    )

    print("## DEBUG: preparing Trainer")
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        logging_dir=os.path.join(OUTPUT_DIR, "logs"),
        per_device_train_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_steps=50,
        save_total_limit=2,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds, data_collator=collator
    )
    print("## DEBUG: beginning Trainer.train()")
    trainer.train()
    print("## DEBUG: training complete. Checkpoints & logs in", OUTPUT_DIR)


def main():
    print("## DEBUG: starting inference")
    signal.signal(signal.SIGINT, handle_interrupt)
    device = setup_device()
    ct_files = get_ct_files()
    if not ct_files:
        print("No JPEG files found in CTscan folder")
        return
    print(f"Found {len(ct_files)} CT scan files:")
    for i, f in enumerate(ct_files, 1):
        print(f"  {i}. {os.path.basename(f)}")
    print("\nLoading model...")
    model, processor = load_model_components()
    model.to(device)
    for i, path in enumerate(ct_files, 1):
        print(f"\n{'='*60}")
        print(f"ANALYZING CT SCAN {i}/{len(ct_files)}")
        print(f"File: {os.path.basename(path)}")
        print(f"{'='*60}")
        start = time.time()
        try:
            pixels, img = load_image(path)
            print(f"Loaded: {pixels.shape}")
        except FileNotFoundError:
            print("File not found, skipping...")
            continue
        print("Analyzing...")
        analysis = generate_analysis(model, processor, create_prompt(img), device)
        elapsed = time.time() - start
        print(f"\nAnalysis ({elapsed:.1f}s):")
        print("-"*40)
        print(analysis.strip())
        print("-"*40)
        # save per-scan output
        out_path = os.path.join(OUTPUT_DIR, f"report_{i}.txt")
        with open(out_path, "w") as f:
            f.write(analysis.strip())
        print(f"## DEBUG: saved report to {out_path}")
        if i < len(ct_files):
            input("\nPress Enter to continue to next scan...")


if __name__ == "__main__":
    assert os.path.isdir(CT_FOLDER), "CTscan folder missing"
    print("## DEBUG: validating conversion helper")
    test_arr = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    test_img = convert_array_to_image(test_arr)
    assert test_img.size == (100, 100), "Array conversion failed"
    train()
    main()
