"""Read the labelled Toronto MIRFlickr data and write the benchmark MAT file.

Use the original flickr_data.tar.gz or the directory containing labels.npy
and image/labelled. See the data instructions for sources and conventions.
Requires Python 3, NumPy and SciPy. No pickled objects are loaded.
"""
import argparse
import hashlib
import io
import tarfile
from pathlib import Path

import numpy as np
from scipy.io import savemat


CHUNKS = (
    "image/labelled/combined-00001-of-00100.npy",
    "image/labelled/combined-00002-of-00100.npy",
    "image/labelled/combined-00003_0-of-00100.npy",
)
FEATURE_HASH = "0acc92124055aa59ee24999647786a1989ff016397786e2a1fd04d22dad49172"
LABEL_HASH = "0250769fa81b514b467236e01044383a74c3440dc08bc9bab7c8d0a80c7f1469"


def read_source(path):
    """Read the four required arrays in canonical order without extracting files."""
    names = (*CHUNKS, "labels.npy")
    if path.is_dir():
        for name in names:
            yield np.load(path / name, mmap_mode="r", allow_pickle=False)
        return
    pending = set(names)
    arrays = {}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            name = entry.name.removeprefix("./").removeprefix("flickr/")
            if name in pending and entry.isfile():
                if entry.size > 160_000_000:
                    raise ValueError(f"Unexpected member size for {name}")
                with archive.extractfile(entry) as stream:
                    value = np.load(io.BytesIO(stream.read()), allow_pickle=False)
                arrays[name] = value
                pending.remove(name)
                if not pending:
                    break
    if pending:
        raise ValueError(f"Missing Toronto files: {sorted(pending)}")
    for name in names:
        yield arrays.pop(name)


def load_toronto(path):
    stream = read_source(path)
    # Skip CLD, CSD and SCD. HTD and EHD are the next 43 and 150 entries.
    descriptors = np.vstack([next(stream)[:, 704:897].copy() for _ in CHUNKS])
    labels = next(stream)
    for array, shape, digest in (
        (descriptors, (25000, 193), FEATURE_HASH),
        (labels, (25000, 38), LABEL_HASH),
    ):
        if array.shape != shape or hashlib.sha256(array.tobytes()).hexdigest() != digest:
            raise ValueError("Unexpected Toronto data or row order")
    return descriptors, labels


def prepare(x, y):
    # The 24 potential annotations, without the 14 relevant (_r1) flags.
    potential = [0, 1, 3, 5, 7, 9, 11, 13, 15, 16, 17, 18,
                 20, 22, 24, 25, 27, 29, 31, 32, 33, 34, 35, 37]
    labels = y[:, potential].astype(np.uint8)
    if labels.sum() != 92902 or len(np.unique(labels, axis=0)) != 2880:
        raise ValueError("Unexpected MIRFlickr classes")
    return dict(data=x[:, 43:].astype(float), target=labels.T)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", nargs="?", type=Path, default=Path("mirflickr.mat"))
    args = parser.parse_args()
    result = prepare(*load_toronto(args.source))
    with args.output.open("xb") as output:
        savemat(output, result, do_compression=True)
