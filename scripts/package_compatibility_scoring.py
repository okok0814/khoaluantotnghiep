"""Pack the week-18 compatibility code and locked pairs for the Colab notebook.

Output: checkpoints/compatibility_scoring.zip (+ compatibility_manifest.json inside).
Upload it to MyDrive/Thesis/UniFashion/week8/inputs/ next to unifashion_completion.zip.
"""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/compatibility_model.py",
    "scripts/extract_compatibility_embeddings.py",
    "scripts/evaluate_compatibility_scoring.py",
    "scripts/package_compatibility_scoring.py",
    "tests/test_compatibility_model.py",
    "logs/week50_compatibility_evaluation/calibration_pairs.csv",
    "logs/week50_compatibility_evaluation/held_out_pairs.csv",
    "logs/week50_compatibility_evaluation/crop_review.csv",
    "logs/week50_compatibility_evaluation/evaluation_manifest.json",
    "logs/week50_compatibility_evaluation/held_out_manifest.json",
    "logs/week50_compatibility_evaluation/compatibility_results.csv",
    "logs/week50_compatibility_evaluation/compatibility_metrics.csv",
]


def main():
    out = ROOT / "checkpoints/compatibility_scoring.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")  # Linux line endings on Colab
            manifest[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("compatibility_manifest.json", json.dumps({"files": manifest}, indent=2))
    print(out, f"{out.stat().st_size:,} bytes, {len(FILES)} files")


if __name__ == "__main__":
    main()
