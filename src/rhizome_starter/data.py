"""Small, learnable colour classes. Supply an NPZ with uint8 NHWC images and integer labels to use local data."""

import hashlib
from pathlib import Path

import numpy as np
import xylax
from xylax.core import LoaderOptions, TopologySpec
from xylax.multimodal import VisionTextSpec
from xylax.sources import wrap
from xylax.text import TextSpec, TokenizerConfig
from xylax.vision.specs import VisionClassificationSpec

SPLITS = {
    "train": (31, 30),
    "calibration": (41, 16),
    "screen": (51, 16),
    "final": (61, 16),
}
BATCH = 8


def records(split, local: Path | None = None):
    seed, count = SPLITS[split]
    if local is None:
        rng = np.random.default_rng(seed)
        labels = np.arange(count) % 4
        palette = np.array(
            [[210, 30, 30], [30, 210, 30], [30, 30, 210], [210, 210, 30]]
        )
        noise = rng.integers(-20, 21, size=(count, 16, 16, 3))
        images = (palette[labels, None, None, :] + noise).astype(np.uint8)
    else:
        with np.load(local / f"{split}.npz", allow_pickle=False) as archive:
            images, labels = archive["images"], archive["labels"]
        if (
            images.dtype != np.uint8
            or images.shape != (len(labels), 16, 16, 3)
            or len(labels) < (2 * BATCH if split == "train" else 1)
            or labels.ndim != 1
            or labels.dtype.kind not in "iu"
            or labels.min() < 0
            or labels.max() >= 4
        ):
            raise ValueError(
                "Expected at least two batches for training and uint8 [N,16,16,3] images and integer [N] classes 0..3"
            )
    return [
        {
            "image": image,
            "label": int(y),
            "input_ids": np.array([5, int(y) + 1], np.int32),
            "example_id": f"{split}-{i}",
        }
        for i, (image, y) in enumerate(zip(images, labels, strict=True))
    ]


def epoch(split="train", *, paired=False, state=None, local=None, topology=None):
    vision = VisionClassificationSpec(
        image_size=16, val_resize_size=16, augment_type="none", num_classes=4
    )
    spec = vision
    if paired:
        text = TextSpec(
            tokenizer=TokenizerConfig.pretokenized(), max_length=4, labeled=False
        )
        spec = VisionTextSpec.from_branches(vision, text, labeled=True, num_classes=4)
    rows = records(split, local)
    digest = hashlib.sha256(split.encode())
    for row in rows:
        digest.update(row["image"].tobytes())
        digest.update(row["input_ids"].tobytes())
    source = wrap(rows, split=split, fingerprint=digest.hexdigest())
    return xylax.load_replay_epoch(
        source,
        spec,
        loader_options=LoaderOptions(
            global_batch_size=BATCH,
            mode="train" if split == "train" else "eval",
            seed=7,
            num_workers=0,
            drop_remainder=False,
            metadata_mode="numeric_only",
        ),
        epoch=0,
        state=state,
        topology=topology or TopologySpec(),
    )
