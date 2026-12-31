"""Bezpieczny zapis na klastrze: pliki atomowe + logi dopisywane na bieżąco."""
from __future__ import annotations

import csv
import json
import os
import pickle
from pathlib import Path


def save_pickle_atomic(obj, path) -> None:
    """Zapis do pliku tymczasowego + os.replace: ubity job nie zostawi uszkodzonego pliku."""
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def write_json_atomic(obj, path) -> None:
    path = str(path)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=str)
    os.replace(tmp, path)


class CsvLogger:
    """Dopisuje wiersze do CSV i od razu flushuje (log przeżyje ubicie joba).

    Nagłówek zapisuje tylko, gdy plik jest nowy - dzięki temu ``--resume`` dopisuje do tego samego pliku.
    """

    def __init__(self, path, fieldnames):
        self.path = Path(path)
        self.fieldnames = list(fieldnames)
        new = not self.path.exists() or self.path.stat().st_size == 0
        self._f = open(self.path, "a", newline="")
        self._w = csv.DictWriter(self._f, fieldnames=self.fieldnames, extrasaction="ignore")
        if new:
            self._w.writeheader()
            self._f.flush()

    def log(self, row: dict) -> None:
        self._w.writerow(row)
        self._f.flush()

    def checkpoint_offset(self) -> int:
        """Flush the CSV and return its committed size in bytes."""
        self._f.flush()
        os.fsync(self._f.fileno())

        return os.fstat(self._f.fileno()).st_size

    def close(self) -> None:
        self._f.close()

def restore_csv(path: Path, offset: int) -> None:
    """Restore a CSV file to its last committed checkpoint offset."""
    path = Path(path)

    if type(offset) is not int or offset < 0:
        raise ValueError(f"Invalid CSV checkpoint offset: {offset}")

    if not path.exists():
        if offset == 0:
            return

        raise ValueError(
            f"Missing CSV file required by checkpoint: {path}"
        )

    with path.open("r+b") as file:
        size = os.fstat(file.fileno()).st_size

        if size < offset:
            raise ValueError(
                f"CSV file is shorter than its checkpoint: {path}"
            )

        if size > offset:
            file.truncate(offset)
            file.flush()
            os.fsync(file.fileno())
