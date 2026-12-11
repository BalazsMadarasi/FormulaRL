"""Verify the independently acquired Spa files against their recorded checksums."""

import argparse
import json
from pathlib import Path

from scripts.acquire_spa_spw import source_is_cached

MANIFESTS = (
    "spw_fia_manifest.json",
    "osm_proj_manifest.json",
    "spw_relief_manifest.json",
    "spw_dtm_manifest.json",
    "spw_historical_ortho_manifest.json",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache/independent/spa"))
    args = parser.parse_args()
    totals = 0
    for name in MANIFESTS:
        manifest = json.loads((args.cache / name).read_bytes())
        records = manifest["files"]
        if not records:
            raise ValueError(f"{name} has no source records.")
        for filename in records:
            if Path(filename).name != filename or not source_is_cached(
                args.cache / filename, manifest
            ):
                raise ValueError(f"Missing or altered source {filename} from {name}.")
        print(f"{name}: verified {len(records)} files")
        totals += len(records)
    print(f"Verified {totals} source files.")


if __name__ == "__main__":
    main()
