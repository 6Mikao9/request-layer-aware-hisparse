"""Atomic publication of the certified prefix of a sequential native capture."""

import json
import os
from pathlib import Path
import tempfile


def publish(path, data, replace=False):
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
        if os.name == "posix":
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        Path(tmp).unlink(missing_ok=True)


def progress(base, entries, done):
    publish(base / "completed-cohort.json", entries[:done], replace=True)
    if done == len(entries):
        path = base / "cohort.json"
        if path.exists():
            if json.loads(path.read_bytes()) != entries:
                raise ValueError("final cohort differs from plan")
        else:
            publish(path, entries)
