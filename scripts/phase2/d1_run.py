"""Run the d1 System One arm (zero-shot or LoRA). See `triage.nn.d1_runner` for the arguments.

Usage (on Kaggle, from notebooks/13_d1_run.ipynb):
    python scripts/phase2/d1_run.py --mode final --method lora --name f-d1-lora-s42 --confirm-final
"""

from triage.nn.d1_runner import main

if __name__ == "__main__":
    main()
