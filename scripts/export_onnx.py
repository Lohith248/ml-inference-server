"""Export the sentiment model to ONNX. Needs requirements-build.txt (torch + optimum).

Usage: python scripts/export_onnx.py [output_dir]   (default: onnx_model)
"""

import sys

from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

out = sys.argv[1] if len(sys.argv) > 1 else "onnx_model"
ORTModelForSequenceClassification.from_pretrained(MODEL_NAME, export=True).save_pretrained(out)
AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(out)
print(f"Exported {MODEL_NAME} to {out}/")
