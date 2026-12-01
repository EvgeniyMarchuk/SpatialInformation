"""Read ModelNet40 and cache the geometry shared by all runs."""

import hashlib
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
from scipy.spatial import cKDTree


ARCHIVE_NAME = "modelnet40_ply_hdf5_2048.zip"
ARCHIVE_SHA256 = "f01b8189281fae5790e39deb9f3eca86e446b771bdc665c6ad05f28d039b20e7"
NUM_CLASSES = 40
NUM_POINTS = 1024
CENTERS_1 = 128
CENTERS_2 = 32
NEIGHBORS = 16
SPLIT_SEED = 2026
VALIDATION_FRACTION = 0.1


@dataclass(frozen=True)
class Clouds:
    xyz: np.ndarray
    labels: np.ndarray
    centers: np.ndarray
    input_neighbors: np.ndarray
    neighbors_1: np.ndarray
    neighbors_2: np.ndarray
    classes: tuple[str, ...]


def archive_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_split(archive: Path, split: str) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    shards, expected_count = {"train": (5, 9840), "test": (2, 2468)}[split]
    coordinates, labels = [], []
    prefix = Path(ARCHIVE_NAME).stem
    with ZipFile(archive) as dataset:
        names = dataset.read(f"{prefix}/shape_names.txt").decode("ascii")
        classes = tuple(names.splitlines())
        for shard in range(shards):
            name = f"{prefix}/ply_data_{split}{shard}.h5"
            with h5py.File(io.BytesIO(dataset.read(name))) as file:
                coordinates.append(file["data"][:, :NUM_POINTS, :3].astype(np.float32))
                labels.append(file["label"][:].reshape(-1).astype(np.int64))

    xyz = np.concatenate(coordinates)
    targets = np.concatenate(labels)
    if xyz.shape != (expected_count, NUM_POINTS, 3) or len(targets) != expected_count:
        raise ValueError(f"Unexpected ModelNet40 {split} shapes: {xyz.shape}, {targets.shape}")
    if len(classes) != NUM_CLASSES or not np.array_equal(np.unique(targets), np.arange(NUM_CLASSES)):
        raise ValueError(f"Expected all {NUM_CLASSES} class indices in ModelNet40 {split}")
    if not np.isfinite(xyz).all():
        raise ValueError(f"Non-finite coordinates in ModelNet40 {split}")
    xyz -= xyz.mean(axis=1, keepdims=True)
    radius = np.sqrt(np.einsum("bni,bni->bn", xyz, xyz)).max(axis=1)
    xyz /= np.maximum(radius, 1e-8)[:, None, None]
    return xyz, targets, classes


def farthest_points(xyz: np.ndarray) -> np.ndarray:
    """Use FPS with a deterministic first point, farthest from the centroid."""
    batch_size, point_count, _ = xyz.shape
    rows = np.arange(batch_size)
    current = np.einsum("bni,bni->bn", xyz, xyz).argmax(axis=1)
    nearest = np.full((batch_size, point_count), np.inf, dtype=np.float32)
    centers = np.empty((batch_size, CENTERS_1), dtype=np.int16)
    for step in range(CENTERS_1):
        centers[:, step] = current
        delta = xyz - xyz[rows, current, None]
        squared_distance = np.einsum("bni,bni->bn", delta, delta)
        np.minimum(nearest, squared_distance, out=nearest)
        nearest[rows, current] = -1.0
        current = nearest.argmax(axis=1)
    return centers


def prepare_split(archive: Path, split: str, digest: str) -> Clouds:
    layout = f"{NUM_POINTS}-{CENTERS_1}-{CENTERS_2}-k{NEIGHBORS}"
    cache = archive.parent / f"modelnet40_{split}_{layout}_{digest[:12]}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        arrays["classes"] = tuple(arrays["classes"].tolist())
        return Clouds(**arrays)

    xyz, labels, classes = read_split(archive, split)
    centers = np.empty((len(xyz), CENTERS_1), dtype=np.int16)
    for start in range(0, len(xyz), 128):
        end = start + 128
        centers[start:end] = farthest_points(xyz[start:end])

    input_neighbors = np.empty((len(xyz), CENTERS_1, NEIGHBORS), dtype=np.int16)
    neighbors_1 = np.empty_like(input_neighbors)
    neighbors_2 = np.empty((len(xyz), CENTERS_2, NEIGHBORS), dtype=np.int16)
    for index, cloud in enumerate(xyz):
        xyz_1 = cloud[centers[index]]
        xyz_2 = xyz_1[:CENTERS_2]
        input_neighbors[index] = cKDTree(cloud).query(xyz_1, k=NEIGHBORS)[1]
        neighbors_1[index] = cKDTree(xyz_1).query(xyz_1, k=NEIGHBORS)[1]
        neighbors_2[index] = cKDTree(xyz_2).query(xyz_2, k=NEIGHBORS)[1]

    clouds = Clouds(xyz, labels, centers, input_neighbors, neighbors_1, neighbors_2, classes)
    with tempfile.NamedTemporaryFile(dir=cache.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez(temporary, **vars(clouds))
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    return clouds


def train_validation_indices(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SPLIT_SEED)
    train, validation = [], []
    for class_id in range(NUM_CLASSES):
        members = rng.permutation(np.flatnonzero(labels == class_id))
        validation_count = max(1, round(len(members) * VALIDATION_FRACTION))
        validation.append(members[:validation_count])
        train.append(members[validation_count:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(validation))
