"""Read the F22_payload prefix from 56-column NPY files and reproduce the CV split."""

import numpy as np


# Zero-based source columns, in checkpoint order. Payload length comes last.
_FIELDS = (
    (2, "frame.time_delta"),
    (7, "ip.version"),
    (8, "ip.hdr_len"),
    (10, "ip.dsfield.dscp"),
    (12, "ip.len"),
    (17, "ip.flags.mf"),
    (18, "ip.frag_offset"),
    (20, "ip.proto"),
    (28, "tcp.hdr_len"),
    (30, "tcp.flags.res"),
    (31, "tcp.flags.cwr"),
    (32, "tcp.flags.urg"),
    (33, "tcp.flags.ack"),
    (34, "tcp.flags.push"),
    (35, "tcp.flags.reset"),
    (36, "tcp.flags.syn"),
    (37, "tcp.flags.fin"),
    (44, "tcp.time_delta"),
    (47, "tcp.segment"),
    (48, "tcp.segment.count"),
    (55, "direction"),
    (54, "l4_payload_len"),
)
COLS, FIELD_NAMES = zip(*_FIELDS)
_SEGMENT = COLS.index(47)
_FRAME_NUMBER = 4


class FlowArchive:
    """Memory-map aligned [flows, packets, 56] features and zero-based labels."""

    def __init__(self, features, labels, window=20):
        self.raw = np.load(features, mmap_mode="r", allow_pickle=False)
        self.y = np.load(labels, mmap_mode="r", allow_pickle=False)
        if self.raw.ndim != 3 or self.raw.shape[2] != 56 or self.raw.dtype.kind not in "fiu":
            raise ValueError("Expected a numeric [N, S, 56] feature array")
        if not isinstance(window, (int, np.integer)) or not 1 <= window <= self.raw.shape[1]:
            raise ValueError("Packet window must fit the stored prefix")
        if not len(self.raw) or self.y.shape != (len(self.raw),) or self.y.dtype.kind not in "iu":
            raise ValueError("Expected one integer class label per flow")
        classes = np.unique(self.y)
        self.num_classes = len(classes)
        if not np.array_equal(classes, np.arange(self.num_classes)):
            raise ValueError("Class IDs must be contiguous and start at zero")
        self.window = window
        self._times = np.arange(window)
        self._cols = np.asarray(COLS)

    def __len__(self):
        return len(self.y)

    def read(self, ids):
        """Return float32 X [B,T,22], float32 additive mask [B,1,1,T] and int64 y [B]."""
        ids = np.asarray(ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu":
            raise ValueError("Expected a vector of integer source row IDs")
        if np.any(ids < 0) or np.any(ids >= len(self)):
            raise IndexError("Flow index out of bounds")
        # Broadcast all indices at once so a batch never copies the full packet table.
        x = self.raw[ids[:, None, None], self._times[:, None], self._cols].astype(
            np.float32, copy=False
        )
        frame = self.raw[ids[:, None], self._times, _FRAME_NUMBER]
        valid = frame > 0
        if not np.isfinite(frame).all() or not valid.any(axis=1).all():
            raise ValueError("Invalid frame numbers or empty flow in prefix")
        if not np.isfinite(x).all():
            raise ValueError("Non-finite feature in prefix")
        segment = x[:, :, _SEGMENT]
        segment[:] = np.where(segment == -1, -1, segment > 0)
        if np.any(np.abs(x) > np.finfo(np.float16).max):
            raise ValueError("Feature exceeds FP16 range after tcp.segment sanitization")
        mask = np.where(valid, 0, -10000).astype(np.float32)[:, None, None, :]
        return x, mask, self.y[ids].astype(np.int64, copy=False)


def _validate_split(split, size):
    """Require three disjoint, nonempty sets covering every source row exactly once."""
    for key in ("train", "val", "test"):
        ids = split.get(key)
        if ids is None or ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
            raise ValueError(f"Invalid or missing {key} indices")
    if not np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(size)):
        raise ValueError("Split must partition all source row IDs exactly once")
    return split


def make_split(labels, fold=0, seed=999):
    """Use one stratified third for testing and 10% of the remainder for validation."""
    from sklearn.model_selection import StratifiedKFold, train_test_split

    labels = np.asarray(labels)
    if fold not in range(3) or labels.ndim != 1:
        raise ValueError("Expected fold 0, 1 or 2 and a label vector")
    outer = StratifiedKFold(3, shuffle=True, random_state=seed)
    dev, test = list(outer.split(labels, labels))[fold]
    train, val = train_test_split(dev, test_size=0.1, stratify=labels[dev], random_state=seed)
    return _validate_split({"train": train, "val": val, "test": test}, len(labels))


def load_split(path, size):
    """Read ordered train, val and test row IDs from one NPZ file."""
    with np.load(path, allow_pickle=False) as data:
        split = {key: data[key] for key in ("train", "val", "test") if key in data}
    return _validate_split(split, size)
