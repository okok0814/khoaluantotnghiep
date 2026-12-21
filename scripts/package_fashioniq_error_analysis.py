"""Pack the Week 19 (Week 51) FashionIQ error-analysis code and verified inputs for Colab.

Output: checkpoints/fashioniq_error_analysis.zip (+ error_analysis_manifest.json inside).
Upload it to MyDrive/Thesis/UniFashion/week8/inputs/ next to unifashion_completion.zip
and unifashion_week8_data.zip.
"""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/fashioniq_error_analysis.py",
    "scripts/analyze_fashioniq_errors.py",
    "scripts/extract_fashioniq_error_embeddings.py",
    "scripts/visualize_fashioniq_embeddings.py",
    "scripts/package_fashioniq_error_analysis.py",
    "tests/test_fashioniq_error_analysis.py",
    "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score_per_query.csv",
    "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_caption_score_per_query.csv",
    "logs/week41_fashioniq_evaluation/evaluation_data/gallery_captions.json",
]


def main():
    out = ROOT / "checkpoints/fashioniq_error_analysis.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")  # Linux line endings on Colab
            manifest[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("error_analysis_manifest.json", json.dumps({"files": manifest}, indent=2))
    print(out, f"{out.stat().st_size:,} bytes, {len(FILES)} files")


if __name__ == "__main__":
    main()
