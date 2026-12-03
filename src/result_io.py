from __future__ import annotations

import csv
import fcntl
from pathlib import Path


def save_results(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.seek(0)
            header = next(csv.reader(handle), None)
            if header is None:
                header = list(results)
                handle.seek(0, 2)
                csv.DictWriter(handle, fieldnames=header).writeheader()
            elif set(header) != set(results):
                missing = sorted(set(header) - set(results))
                extra = sorted(set(results) - set(header))
                raise ValueError(
                    f"Result CSV schema mismatch for {path}: "
                    f"missing={missing}, extra={extra}"
                )
            handle.seek(0, 2)
            csv.DictWriter(handle, fieldnames=header).writerow(results)
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
