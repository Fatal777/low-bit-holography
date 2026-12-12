"""The clean data split never lets a validation or test image into training."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments"))
from phase4_train import split_images  # noqa: E402


def _folder(root, name, n, offset):
    d = root / name
    d.mkdir()
    for i in range(n):  # each image is a constant grey level, so images are identifiable after loading
        Image.fromarray(np.full((80, 80), offset + i, np.uint8)).save(d / f"{i:04d}.png")
    return d


def _ids(ims):
    return {int(im[0, 0]) for im in ims}


def test_clean_split_is_disjoint(tmp_path):
    train_dir, test_dir = _folder(tmp_path, "train", 12, 0), _folder(tmp_path, "valid", 6, 100)
    train, val, test = split_images(test_dir, 4, 3, 32, train_data=train_dir)
    assert len(train) == 9 and len(val) == 3 and len(test) == 4
    assert _ids(val) <= set(range(12)) and _ids(test) <= set(range(100, 106))
    assert not (_ids(train) & _ids(val)) and not (_ids(train) & _ids(test))


def test_legacy_split_is_disjoint(tmp_path):
    train, val, test = split_images(_folder(tmp_path, "valid", 10, 0), 3, 2, 32)
    assert (len(train), len(val), len(test)) == (5, 2, 3)
    assert not (_ids(train) & _ids(val)) and not ((_ids(train) | _ids(val)) & _ids(test))
