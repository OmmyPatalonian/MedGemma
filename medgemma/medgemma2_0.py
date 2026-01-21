#!/usr/bin/env python3
import os
import sys
import time
import signal
import glob
import inspect
import numpy as np
import torch
from torch.utils.data import Dataset  # (unused but kept)
from PIL import Image
from collections import defaultdict

# ---------------------------------------------------------------------
# entry_points() compatibility shim for Py3.9 + torch/accelerate
# ---------------------------------------------------------------------
try:
    import importlib.metadata as _im_std
except Exception:
    import importlib_metadata as _im_std

try:
    import importlib_metadata as _im_backport
except ImportError:
    _im_backport = None

_orig_entry_points = getattr(_im_std, "entry_points", None)

def _compat_entry_points(*args, **kwargs):
    grp = kwargs.pop("group", None)
    try:
        eps = _orig_entry_points(*args, **kwargs)
    except TypeError:
        eps = _orig_entry_points()

    if hasattr(eps, "select"):  # new-style
        return eps.select(group=grp) if grp else eps

    if isinstance(eps, dict):   # old dict style
        return eps.get(grp, []) if grp else eps

    if grp:  # flat iterable
        return [ep for ep in eps if getattr(ep, "group", None) == grp]

    by_group = defaultdict(list)
    for ep in eps:
        g = getattr(ep, "group", None)
        if g is not None:
            by_group[g].append(ep)

    class _EPDict(dict):
        def get(self, k, default=None):
            return super().get(k, default)

    return _EPDict(by_group)

if _orig_entry_points is not None:
    _im_std.entry_points = _compat_entry_points
    if _im_backport is not None:
        _im_backport.entry_points = _compat_entry_points
    sys.modules['importlib_metadata'] = _im_backport or _im_std

# ---------------------------------------------------------------------
# OPTIONAL: ensure local LLaVA clone is on PYTHONPATH
# ---------------------------------------------------------------------
LLAVA_ROOT = os.path.join(os.path.dirname(__file__), "LLaVA")
if os.path.isdir(os.path.join(LLAVA_ROOT, "llava")) and LLAVA_ROOT not in sys.path:
    sys.path.insert(0, LLAVA_ROOT)

# ---------------------------------------------------------------------
# accelerate + HF cache shims (must be BEFORE importing transformers/peft)
# ---------------------------------------------------------------------
# ---- accelerate shim ----
try:
    import accelerate.utils.memory as _acc_mem
    if not hasattr(_acc_mem, "clear_device_cache"):
        def clear_device_cache():
            import torch as _t
            if _t.cuda.is_available():
                _t.cuda.empty_cache()
                try:
                    _t.cuda.ipc_collect()
                except Exception:
                    pass
        _acc_mem.clear_device_cache = clear_device_cache
except Exception:
    pass

# ---- HF cache export shim ----
try:
    import transformers as _tf_root
    from transformers import cache_utils as _cu
    for _n in ("Cache", "DynamicCache", "EncoderDecoderCache", "HybridCache"):
        if hasattr(_cu, _n) and not hasattr(_tf_root, _n):
            setattr(_tf_root, _n, getattr(_cu, _n))
except Exception:
    pass

# ---------------------------------------------------------------------
# HF / PEFT imports AFTER shims
# ---------------------------------------------------------------------
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model

# ---------------------------------------------------------------------
# Try to import LLaVA dataset/collator (support both old/new paths)
# ---------------------------------------------------------------------
MultimodalDataset = None
LlavaDataCollator = None
_llava_import_err = None

try:
    from llava.data.multimodal_dataset import MultimodalDataset as _MD_old
    from llava.data.llava_data_collator import LlavaDataCollator as _LC_old
    MultimodalDataset = _MD_old
    LlavaDataCollator = _LC_old
except Exception as e:
    _llava_import_err = e
    try:
        from llava.train.dataset import (
            LazySupervisedDataset as _MD_new,
            DataCollatorForSupervisedDataset as _LC_new,
        )
        MultimodalDataset = _MD_new
        LlavaDataCollator = _LC_new
        _llava_import_err = None
    except Exception as e2:
        _llava_import_err = (e, e2)

if MultimodalDataset is None or LlavaDataCollator is None:
    raise ImportError(
        f"Failed to import LLaVA dataset/collator. Errors: {_llava_import_err}\n"
        "Make sure you installed LLaVA with `pip install -e <path> --no-deps` "
        "or vendor the files."
    )

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
MODEL_DIR     = "/home/loganj2/arcus/lab/project/src/medgemma/medgemma-4b-it-local"
CT_FOLDER     = "jpg"
ANNOT_FILE    = "ct_reports.json"
OUTPUT_DIR    = "training_outputs"
MAX_TOKENS    = 150
BATCH_SIZE    = 1
EPOCHS        = 10
LEARNING_RATE = 3e-5

# ---------------------------------------------------------------------
# Utils
# ---------------------------------------------------------------------
def handle_interrupt(sig, frame):
    print("\nInterrupted by user")
    sys.exit(0)

def load_image(path):
    print(f"## DEBUG: loading image from {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    img = Image.open(path).convert("RGB")
    pixels = np.array(img, dtype=np.uint16)
    return pixels, img

def convert_array_to_image(arr):
    print("## DEBUG: converting array to image")
    if arr.dtype != np.uint8:
        rng = arr.ptp()
        norm = (255 * (arr - arr.min()) / (rng + 1e-8)).astype(np.uint8)
    else:
        norm = arr
    if norm.ndim == 2:
        return Image.fromarray(norm, mode="L")
    if norm.ndim == 3 and norm.shape[2] == 3:
        return Image.fromarray(norm, mode="RGB")
    raise ValueError("Invalid array shape")

def setup_device():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("Warning: CPU inference will be slow")
    return torch.device(device)

def get_ct_files():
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

def load_model_components():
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
                    "text": (
                        "Analyze this CT scan and provide a medical report in the following format:\n\n"
                        "Findings:\n[Describe what you observe in the scan]\n\n"
                        "Impression:\n[Provide your clinical interpretation and diagnosis]"
                    ),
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

# ---------------------------------------------------------------------
# Helpers to build LLaVA dataset/collator with changing signatures
# ---------------------------------------------------------------------
def build_llava_dataset(annotation_file, processor, image_folder):
    sig = inspect.signature(MultimodalDataset.__init__)
    params = sig.parameters

    kwargs = {}
    # common possibilities across LLaVA versions
    if "annotation_file" in params:
        kwargs["annotation_file"] = annotation_file
    if "data_path" in params:
        kwargs["data_path"] = annotation_file
    if "processor" in params:
        kwargs["processor"] = processor
    if "tokenizer" in params:
        kwargs["tokenizer"] = processor.tokenizer
    if "image_folder" in params:
        kwargs["image_folder"] = image_folder
    if "template" in params:
        kwargs["template"] = "llava_chat"
    # Some versions need mm_use_im_start_end, etc. Use defaults if present.
    for opt in ("mm_use_im_start_end", "image_aspect_ratio"):
        if opt in params:
            # sensible defaults
            kwargs.setdefault(opt, False if "mm_use_im_start_end" == opt else "pad")

    try:
        ds = MultimodalDataset(**kwargs)
        return ds
    except TypeError as e:
        raise RuntimeError(f"Failed to instantiate MultimodalDataset with kwargs {kwargs}\n{e}")

def build_llava_collator(tokenizer):
    sig = inspect.signature(LlavaDataCollator.__init__)
    params = sig.parameters
    kwargs = {}
    if "tokenizer" in params:
        kwargs["tokenizer"] = tokenizer
    if "pad_to_multiple_of" in params:
        kwargs["pad_to_multiple_of"] = 8
    try:
        return LlavaDataCollator(**kwargs)
    except TypeError as e:
        raise RuntimeError(f"Failed to instantiate LlavaDataCollator with kwargs {kwargs}\n{e}")

# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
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

    print("## DEBUG: loading dataset (LLaVA)")
    train_ds = build_llava_dataset(ANNOT_FILE, processor, CT_FOLDER)
    print(f"## DEBUG: dataset size = {len(train_ds)} examples")
    collator = build_llava_collator(processor.tokenizer)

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
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=collator,
    )

    print("## DEBUG: beginning Trainer.train()")
    trainer.train()
    print("## DEBUG: training complete. Checkpoints & logs in", OUTPUT_DIR)

# ---------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------
def main():
    print("## DEBUG: starting inference")
    signal.signal(signal.SIGINT, handle_interrupt)
    device = setup_device()

    ct_files = get_ct_files()
    if not ct_files:
        print(f"No JPEG files found in {CT_FOLDER}")
        return

    print(f"Found {len(ct_files)} CT scan files:")
    for i, f in enumerate(ct_files, 1):
        print(f"  {i}. {os.path.basename(f)}")

    print("\nLoading model...")
    model, processor = load_model_components()
    model.to(device)

    for i, path in enumerate(ct_files, 1):
        print("\n" + "=" * 60)
        print(f"ANALYZING CT SCAN {i}/{len(ct_files)}")
        print(f"File: {os.path.basename(path)}")
        print("=" * 60)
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
        print("-" * 40)
        print(analysis.strip())
        print("-" * 40)

        out_path = os.path.join(OUTPUT_DIR, f"report_{i}.txt")
        with open(out_path, "w") as f:
            f.write(analysis.strip())
        print(f"## DEBUG: saved report to {out_path}")

        if i < len(ct_files):
            input("\nPress Enter to continue to next scan...")

# ---------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------
if __name__ == "__main__":
    assert os.path.isdir(CT_FOLDER), f"{CT_FOLDER} folder missing"

    print("## DEBUG: validating conversion helper")
    test_arr = np.random.randint(0, 255, (100, 100), dtype=np.uint8)
    test_img = convert_array_to_image(test_arr)
    assert test_img.size == (100, 100), "Array conversion failed"

    # Train then run inference
    train()
    main()
