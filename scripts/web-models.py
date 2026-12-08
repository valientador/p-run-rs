"""Write or verify a catalogue for locally hosted PRK demo models."""

import argparse
import hashlib
import json
from pathlib import Path

SUPERTONIC_PROFILES = (
    ("small", "Supertonic 3 Small", "supertonic-3-small.prk", True),
    ("compact", "Supertonic 3 Compact", "supertonic-3-compact.prk", True),
    ("balanced", "Supertonic 3 Balanced", "supertonic-3-balanced.prk", True),
    ("int8", "Supertonic 3 INT8", "supertonic-3-int8.prk", False),
    ("fp32", "Supertonic 3 FP32", "supertonic-3-fp32.prk", False),
)

HOLOS_PROFILES = (
    ("holos-quality", "HolosTTS Quality (UK)", "holostts-quality.prk", True),
    ("holos-balanced", "HolosTTS Balanced (UK)", "holostts-balanced.prk", True),
    ("holos-compact", "HolosTTS Compact (UK)", "holostts-compact.prk", True),
    ("holos-small", "HolosTTS Small (UK)", "holostts-small.prk", True),
    ("holos-mini", "HolosTTS Mini (UK)", "holostts-mini.prk", True),
    ("holos-nano", "HolosTTS Nano (UK)", "holostts-nano.prk", True),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--supertonic-dir", type=Path, default=None,
                        help="Directory containing supertonic-3-*.prk files (default: web/assets).")
    parser.add_argument("--holos-dir", type=Path, default=None,
                        help="Optional directory containing holostts-*.prk files (default: same as supertonic-dir).")
    parser.add_argument("--supertonic-base-url", default="",
                        help="Base URL for Supertonic 3 PRK files (empty string omits url field).")
    parser.add_argument("--holos-base-url", default="",
                        help="Base URL for HolosTTS PRK files (empty string omits url field).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Output models.json path (default: web/assets/models.json).")
    args = parser.parse_args()

    assets = Path(__file__).resolve().parents[1] / "web" / "assets"
    st_dir = args.supertonic_dir or assets
    hl_dir = args.holos_dir or st_dir
    manifest = args.out or (assets / "models.json")

    models = []
    for profile, name, filename, integer in SUPERTONIC_PROFILES:
        file = st_dir / filename
        if not file.exists():
            continue
        row = {
            "id": profile,
            "arch": "supertonic-3",
            "name": name,
            "file": file.name,
            "bytes": file.stat().st_size,
            "sha256": sha256_file(file),
            "w4a8": integer,
        }
        if args.supertonic_base_url:
            row["url"] = args.supertonic_base_url.rstrip("/") + "/" + file.name
        models.append(row)

    for profile, name, filename, integer in HOLOS_PROFILES:
        file = hl_dir / filename
        if not file.exists():
            continue
        row = {
            "id": profile,
            "arch": "holos-v1",
            "name": name,
            "file": file.name,
            "bytes": file.stat().st_size,
            "sha256": sha256_file(file),
            "w4a8": integer,
        }
        if args.holos_base_url:
            row["url"] = args.holos_base_url.rstrip("/") + "/" + file.name
        models.append(row)

    if not models:
        parser.error(f"No PRK model files found in {st_dir} or {hl_dir}")

    content = json.dumps(models, indent=2) + "\n"
    if args.check:
        if manifest.read_text(encoding="utf-8") != content:
            parser.error("the model files do not match models.json")
    else:
        manifest.write_text(content, encoding="utf-8", newline="\n")
    for row in models:
        print(f"{row['name']}: {row['bytes']} bytes  SHA-256 {row['sha256']}")


if __name__ == "__main__":
    main()
