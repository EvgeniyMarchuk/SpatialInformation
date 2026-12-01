"""Run the three learning-rate conditions and evaluate ModelNet40 classification."""

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import Tensor, nn

from modelnet import (
    ARCHIVE_NAME, ARCHIVE_SHA256, CENTERS_1, CENTERS_2, NEIGHBORS, NUM_CLASSES,
    NUM_POINTS, SPLIT_SEED, VALIDATION_FRACTION, Clouds, archive_sha256,
    prepare_split, train_validation_indices,
)
from point_transformer import PointTransformer


LEARNING_RATES = (1e-2, 1e-3, 1e-4)
SEEDS = (17, 42, 73)
EPOCHS = 30
WEIGHT_DECAY = 1e-4
FINAL_LR_RATIO = 0.05
AUGMENTATION = {"scale": [0.9, 1.1], "shift": 0.05, "yaw_degrees": 15}
METRICS = ("oa", "mca", "macro_f1")


@dataclass(frozen=True)
class TensorClouds:
    xyz: Tensor
    labels: Tensor
    centers: Tensor
    input_neighbors: Tensor
    neighbors_1: Tensor
    neighbors_2: Tensor

    @classmethod
    def from_clouds(cls, clouds: Clouds, device: torch.device):
        return cls(**{
            key: torch.as_tensor(getattr(clouds, key), device=device, dtype=dtype)
            for key, dtype in (
                ("xyz", torch.float32), ("labels", torch.long), ("centers", torch.long),
                ("input_neighbors", torch.long), ("neighbors_1", torch.long), ("neighbors_2", torch.long),
            )
        })

    def batch(self, indices: Tensor):
        return tuple(array.index_select(0, indices) for array in vars(self).values())


def atomic_save(payload, path: Path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        writer(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(payload, path: Path):
    atomic_save(
        payload, path,
        lambda value, file: file.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        ),
    )


def classification_metrics(truth: np.ndarray, predicted: np.ndarray):
    matrix = np.bincount(NUM_CLASSES * truth + predicted, minlength=NUM_CLASSES**2)
    matrix = matrix.reshape(NUM_CLASSES, NUM_CLASSES)
    correct = matrix.diagonal()
    support = matrix.sum(axis=1)
    f1_denominator = support + matrix.sum(axis=0)
    recall = np.divide(correct, support, out=np.zeros(NUM_CLASSES), where=support != 0)
    f1 = np.divide(2 * correct, f1_denominator, out=np.zeros(NUM_CLASSES), where=f1_denominator != 0)
    values = {"oa": float(correct.sum() / matrix.sum()), "mca": float(recall.mean()), "macro_f1": float(f1.mean())}
    return values, matrix


def augmentation(count: int, rng: np.random.Generator, device: torch.device):
    angle = np.deg2rad(rng.uniform(-AUGMENTATION["yaw_degrees"], AUGMENTATION["yaw_degrees"], count))
    scale = rng.uniform(*AUGMENTATION["scale"], count)
    matrix = np.zeros((count, 3, 3), dtype=np.float32)
    matrix[:, 0, 0] = matrix[:, 2, 2] = scale * np.cos(angle)
    matrix[:, 0, 2] = scale * np.sin(angle)
    matrix[:, 2, 0] = -matrix[:, 0, 2]
    matrix[:, 1, 1] = scale
    shift = rng.uniform(-AUGMENTATION["shift"], AUGMENTATION["shift"], (count, 1, 3)).astype(np.float32)
    return torch.as_tensor(matrix, device=device), torch.as_tensor(shift, device=device)


def run_epoch(model, clouds, indices, batch_size, optimizer=None, transforms=None, probabilities=False):
    training = optimizer is not None
    model.train(training)
    loss_sums, targets, predictions, scores = [], [], [], []
    with torch.set_grad_enabled(training):
        for start in range(0, len(indices), batch_size):
            end = start + batch_size
            xyz, labels, *topology = clouds.batch(indices[start:end])
            if training:
                matrix, shift = transforms
                xyz = xyz @ matrix[start:end] + shift[start:end]
                optimizer.zero_grad(set_to_none=True)
            logits = model(xyz, *topology)
            loss = nn.functional.cross_entropy(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sums.append(loss.detach() * len(labels))
            targets.append(labels)
            predictions.append(logits.detach().argmax(dim=-1))
            if probabilities:
                scores.append(logits.softmax(dim=-1).amax(dim=-1))

    loss = torch.stack(loss_sums).sum().item() / len(indices)
    if not math.isfinite(loss):
        return None, None
    truth = torch.cat(targets).cpu().numpy()
    predicted = torch.cat(predictions).cpu().numpy()
    values, matrix = classification_metrics(truth, predicted)
    values["loss"] = loss
    details = None
    if probabilities:
        details = {
            "truth": truth, "prediction": predicted, "confidence": torch.cat(scores).cpu().numpy(),
            "confusion": matrix,
        }
    return values, details


def validation_key(record):
    metrics = record["validation"]
    return metrics["oa"], -metrics["loss"]


def write_history(history, path: Path):
    columns = ["epoch", "lr", "seconds", "status"]
    columns += [f"{split}_{key}" for split in ("train", "validation") for key in ("loss", *METRICS)]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for record in history:
            row = {key: record[key] for key in ("epoch", "lr", "seconds", "status")}
            for split in ("train", "validation"):
                row.update({f"{split}_{key}": value for key, value in (record[split] or {}).items()})
            writer.writerow(row)


def train_run(lr, seed, config, clouds, train_ids, val_ids, output, device):
    run_name = f"lr_{lr:.0e}_seed_{seed}"
    directory = output / run_name
    directory.mkdir(exist_ok=True)
    last_path = directory / "last.pt"
    torch.manual_seed(seed)
    model = PointTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=FINAL_LR_RATIO * lr
    )
    history, best, best_weights = [], None, None
    if last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        history, best, best_weights = checkpoint["history"], checkpoint["best"], checkpoint["best_weights"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

    if not history or history[-1]["status"] == "finite":
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            started = perf_counter()
            torch.manual_seed(seed * 10000 + epoch)
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
            permutation = torch.as_tensor(rng.permutation(train_ids), device=device)
            transforms = augmentation(len(train_ids), rng, device)
            train, _ = run_epoch(model, clouds, permutation, config["batch_size"], optimizer, transforms)
            val, _ = run_epoch(model, clouds, val_ids, config["batch_size"])
            status = "finite" if train is not None and val is not None else "diverged"
            record = {
                "epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "status": status,
                "train": train, "validation": val, "seconds": round(perf_counter() - started, 3),
            }
            history.append(record)
            if status == "finite" and (best is None or validation_key(record) > validation_key(best)):
                best = record
                best_weights = {key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()}
            scheduler.step()
            atomic_save({
                "history": history, "best": best, "best_weights": best_weights,
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            }, last_path, torch.save)
            if status == "diverged":
                print(f"{run_name} {epoch:02d}/{config['epochs']}: non-finite train or validation loss", flush=True)
                break
            print(
                f"{run_name} {epoch:02d}/{config['epochs']} | "
                f"loss {train['loss']:.3f}/{val['loss']:.3f} | OA {train['oa']:.2%}/{val['oa']:.2%} | "
                f"{record['seconds']:.1f} s", flush=True,
            )

    write_history(history, directory / "history.csv")
    if best is not None:
        atomic_save(best_weights, directory / "best.pt", torch.save)
    return {
        "run": run_name, "lr": lr, "seed": seed, "status": history[-1]["status"],
        "history": history, "best": best, "seconds": round(sum(row["seconds"] for row in history), 3),
    }


def stats(values):
    if not values:
        return {"mean": None, "sd": None, "n": 0}
    return {
        "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "n": len(values),
    }


def validation_summary(runs):
    groups = []
    for lr in LEARNING_RATES:
        same_lr = [run for run in runs if run["lr"] == lr]
        best = [run["best"]["validation"] for run in same_lr if run["best"] is not None]
        groups.append({
            "lr": lr, "diverged": sum(run["status"] == "diverged" for run in same_lr),
            "validation": {key: stats([metrics[key] for metrics in best]) for key in ("loss", *METRICS)},
        })
    return groups


def validation_group_key(group):
    value = group["validation"]["oa"]["mean"]
    if value is None:
        return -math.inf, -math.inf, -math.inf
    return -group["diverged"], value, -group["validation"]["loss"]["mean"]


def test_runs(runs, groups, archive, digest, output, device, batch_size):
    test = prepare_split(archive, "test", digest)
    clouds = TensorClouds.from_clouds(test, device)
    indices = torch.arange(len(test.labels), device=device)
    model = PointTransformer().to(device)
    for run in runs:
        run["test"] = None
        if run["best"] is None:
            continue
        directory = output / run["run"]
        weights = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
        run["test"], details = run_epoch(model, clouds, indices, batch_size, probabilities=True)
        if details is None:
            raise RuntimeError(f"Non-finite test loss for {run['run']} at the selected checkpoint")
        np.savez(directory / "test_predictions.npz", **details)
        print(f"{run['run']} | test OA {run['test']['oa']:.2%}", flush=True)

    for group in groups:
        tested = [run["test"] for run in runs if run["lr"] == group["lr"] and run["test"] is not None]
        group["test"] = {key: stats([metrics[key] for metrics in tested]) for key in ("loss", *METRICS)}
    return np.bincount(test.labels, minlength=NUM_CLASSES).tolist()


def hardware_info(device):
    info = {"os": platform.platform(), "cpu": platform.processor(), "logical_cpus": os.cpu_count()}
    if platform.system() == "Darwin":
        description = subprocess.check_output(
            ["system_profiler", "SPHardwareDataType", "-json"], text=True, timeout=15
        )
        hardware = json.loads(description)["SPHardwareDataType"][0]
        info.update(cpu=hardware.get("chip_type", info["cpu"]), memory=hardware.get("physical_memory"))
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
        info["cuda"] = torch.version.cuda
    elif device.type == "mps":
        info["gpu"] = info["cpu"]
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data") / ARCHIVE_NAME)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--batch-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use a positive epoch count and distinct non-negative seeds")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(args.device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    digest = archive_sha256(args.archive)
    if digest != ARCHIVE_SHA256:
        parser.error(f"Unexpected SHA-256 for {args.archive}: {digest}")
    config = {
        "epochs": args.epochs, "seeds": args.seeds, "batch_size": args.batch_size, "device": device.type,
        "learning_rates": list(LEARNING_RATES), "optimizer": "AdamW", "weight_decay": WEIGHT_DECAY,
        "loss": "CrossEntropyLoss", "initial_lr_schedule": "cosine", "final_lr_ratio": FINAL_LR_RATIO,
        "augmentation": AUGMENTATION, "split_seed": SPLIT_SEED, "validation_fraction": VALIDATION_FRACTION,
        "points": NUM_POINTS, "stage_points": [CENTERS_1, CENTERS_2], "k": NEIGHBORS,
        "archive_sha256": digest, "python": platform.python_version(),
        "versions": {name: version(name) for name in ("torch", "numpy", "scipy", "h5py", "matplotlib", "open3d")},
        "hardware": hardware_info(device),
        "parameters": sum(parameter.numel() for parameter in PointTransformer().parameters()),
    }
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "config.json"
    if config_path.exists():
        stored = json.loads(config_path.read_text(encoding="utf-8"))
        config["date"] = stored["date"]
        if stored != config:
            parser.error("The output directory contains a different experiment. Choose a new --output path.")
    else:
        config["date"] = datetime.now(ZoneInfo("Europe/Moscow")).date().isoformat()
        write_json(config, config_path)

    print(f"Preparing ModelNet40 train/validation on {device.type}", flush=True)
    train = prepare_split(args.archive, "train", digest)
    train_ids, val_ids = train_validation_indices(train.labels)
    val_indices = torch.as_tensor(val_ids, device=device)
    clouds = TensorClouds.from_clouds(train, device)
    runs = [
        train_run(lr, seed, config, clouds, train_ids, val_indices, output, device)
        for lr in LEARNING_RATES for seed in args.seeds
    ]
    del clouds
    groups = validation_summary(runs)
    winner = max(groups, key=validation_group_key)
    if winner["validation"]["oa"]["mean"] is None:
        raise RuntimeError("All runs diverged before obtaining a finite validation checkpoint")
    selected_lr = winner["lr"]
    example_run = next(run for run in runs if run["lr"] == selected_lr and run["best"] is not None)
    write_json({"selected_lr": selected_lr, "example_run": example_run["run"], "groups": groups}, output / "selection.json")
    print(f"Validation selected lr={selected_lr:g}. Evaluating the official test split.", flush=True)
    test_counts = test_runs(runs, groups, args.archive, digest, output, device, args.batch_size)
    data = {
        "classes": train.classes,
        "train": np.bincount(train.labels[train_ids], minlength=NUM_CLASSES).tolist(),
        "validation": np.bincount(train.labels[val_ids], minlength=NUM_CLASSES).tolist(),
        "test": test_counts,
    }
    write_json({
        "config": config, "data": data, "runs": runs, "groups": groups,
        "selected_lr": selected_lr, "example_run": example_run["run"],
    }, output / "summary.json")


if __name__ == "__main__":
    main()
