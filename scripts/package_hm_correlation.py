"""Pack the Week 20 (Week 52) H&M embedding-purchase correlation code for Colab.

Output: checkpoints/hm_embedding_correlation.zip (+ hm_correlation_manifest.json inside).
Upload it to MyDrive/Thesis/UniFashion/week8/inputs/ next to unifashion_completion.zip.
"""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "src/hm_embedding_correlation.py",
    "scripts/extract_hm_embeddings.py",
    "scripts/analyze_hm_correlation.py",
    "scripts/package_hm_correlation.py",
    "tests/test_hm_embedding_correlation.py",
]


def main():
    out = ROOT / "checkpoints/hm_embedding_correlation.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")  # Linux line endings on Colab
            manifest[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("hm_correlation_manifest.json", json.dumps({"files": manifest}, indent=2))
    print(out, f"{out.stat().st_size:,} bytes, {len(FILES)} files")


if __name__ == "__main__":
    main()
