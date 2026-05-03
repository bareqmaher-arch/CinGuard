"""Run this once to see what labels the model actually outputs."""
from transformers import pipeline
from PIL import Image
import numpy as np

print("Loading model...")
clf = pipeline("image-classification", model="Falconsai/nsfw_image_detection", top_k=None)

# Create a simple test image (gray)
img = Image.fromarray(np.full((224, 224, 3), 128, dtype=np.uint8))
result = clf(img)
print("\n=== Model output labels ===")
for r in result:
    print(f"  label: '{r['label']}'  score: {r['score']:.4f}")
print("\nUse these exact label names in your code!")
