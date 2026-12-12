"""Clean corrupted JSONL metric files that contain bare NaN/Infinity tokens."""
import os
import re

metrics_dir = os.path.expanduser("~\\AppData\\Roaming\\NeuralForge\\metrics")
if not os.path.exists(metrics_dir):
    print("No metrics dir found")
    exit()

fixed_count = 0
for fname in os.listdir(metrics_dir):
    if not fname.endswith(".jsonl"):
        continue
    fpath = os.path.join(metrics_dir, fname)
    with open(fpath, "r", encoding="utf-8") as f:
        content = f.read()

    # Check for bare NaN, Infinity, -Infinity tokens (not inside quotes)
    has_nan = ": NaN" in content or ": -NaN" in content
    has_inf = ": Infinity" in content or ": -Infinity" in content

    if has_nan or has_inf:
        new_content = content.replace(": NaN", ": null")
        new_content = new_content.replace(": -NaN", ": null")
        new_content = new_content.replace(": Infinity", ": null")
        new_content = new_content.replace(": -Infinity", ": null")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(new_content)
        fixed_count += 1
        print(f"Fixed: {fname}")

print(f"Done. Fixed {fixed_count} files.")
