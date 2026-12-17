# Kaggle Training Workflow (SmolVLA)

This directory stays completely separate from Fulcrum's 1,000 Hz Rust controller (`crates/fulcrum-control`).

## Why Kaggle Free GPU
- Kaggle gives **2 x NVIDIA T4 (16 GB VRAM each, ~30 hrs/week free, 12 hr max per run)**.
- `/kaggle/working` has a ~20 GB output cap, so the notebook puts Hugging Face caches in `/tmp/hf_cache` (`HF_HOME=/tmp/hf_cache`) and uses `fp16` (Turing T4 has no native `bf16` hardware support).

## Steps
1. Open [Kaggle Notebooks](https://www.kaggle.com/code), click **File -> Import Notebook**, and upload `training/kaggle_smolvla_libero.ipynb`.
2. In the right sidebar:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. In Cell 3, start with `HuggingFaceVLA/smol-libero` (~1.8 GB) to verify the pipeline end-to-end cleanly, or switch to `lerobot/libero` (~34 GB) if `/tmp` has >= 42 GiB free.
4. Click **Run All** (or **Save Version -> Save & Run All** to run in the background up to 12 hours).
5. Download `/kaggle/working/smolvla_libero_final.tar.gz` (~1.5–1.8 GB) from the Kaggle Output tab onto your Mac to evaluate locally inside `.venv` against LIBERO.
