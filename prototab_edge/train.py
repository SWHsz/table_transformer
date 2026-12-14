"""Train ProtoTab-Edge from scratch or evaluate a saved state dict."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import FlowArchive, load_split, make_split
from .model import ProtoTabEdge


class Batches:
    """Read only the selected prefix, optionally caching compact tensors on device."""

    def __init__(self, archive, device, preload=False):
        self.archive = archive
        self.device = device
        self.cache = None
        if preload:
            for start in range(0, len(archive), 4096):
                stop = min(len(archive), start + 4096)
                chunk = self.read(np.arange(start, stop))
                if self.cache is None:
                    self.cache = tuple(t.new_empty(len(archive), *t.shape[1:]) for t in chunk)
                for dst, src in zip(self.cache, chunk):
                    dst[start:stop].copy_(src)

    def read(self, ids):
        return tuple(torch.as_tensor(a, device=self.device) for a in self.archive.read(ids))

    def __call__(self, ids, size):
        if self.cache is not None:
            for ix in torch.as_tensor(ids, dtype=torch.long, device=self.device).split(size):
                yield tuple(t[ix] for t in self.cache)
        else:
            for start in range(0, len(ids), size):
                yield self.read(ids[start:start + size])


def metrics(y, pred, classes):
    """All classes have equal weight in macro-F1, with zero for an empty class."""
    cm = np.bincount(y * classes + pred, minlength=classes**2).reshape(classes, classes)
    den = cm.sum(1) + cm.sum(0)
    f1 = np.divide(2 * cm.diagonal(), den, out=np.zeros(classes), where=den > 0)
    return {"accuracy": float(np.mean(y == pred)), "macro_f1": float(f1.mean())}


@torch.inference_mode()
def evaluate(model, batches, ids, size, bf16):
    model.eval()
    outputs = []
    for x, mask, _ in batches(ids, size):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            outputs.append(model(x, mask))
    logits = torch.cat(outputs).float().cpu().numpy()
    if not np.isfinite(logits).all():
        raise FloatingPointError("Non-finite logits")
    y = batches.archive.y[ids].astype(np.int64)
    pred = logits.argmax(axis=1)
    return metrics(y, pred, model.num_classes), {"ids": ids, "y": y, "pred": pred}


def fit(model, batches, split, out, args, bf16):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3e-4, weight_decay=0.01, fused=batches.device.type == "cuda"
    )
    warmup = min(4, args.epochs - 1)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - warmup, eta_min=1e-5
    )
    scheduler = cosine
    if warmup:
        linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.2, total_iters=warmup)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [linear, cosine], [warmup])

    best = -1.0
    best_epoch = None
    with (out / "history.jsonl").open("x") as log:
        for epoch in range(1, args.epochs + 1):
            order = np.random.default_rng(args.seed + epoch).permutation(split["train"])
            model.train()
            loss_sum = torch.zeros((), device=batches.device)
            for x, mask, y in batches(order, args.batch_size):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    loss = F.cross_entropy(model(x, mask).float(), y, label_smoothing=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                loss_sum += loss.detach() * len(y)
            val, _ = evaluate(model, batches, split["val"], args.eval_batch_size, bf16)
            if val["macro_f1"] > best:
                best, best_epoch = val["macro_f1"], epoch
                tmp = out / "best.pt.tmp"
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, tmp)
                tmp.replace(out / "best.pt")
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   "loss": loss_sum.item() / len(order), "val": val}
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(f"{out.name} epoch {epoch}  loss {row['loss']:.5f}  "
                  f"val macro-F1 {val['macro_f1']:.4%}", flush=True)
            scheduler.step()
    return best_epoch


def run_fold(args, batches, split, out, bf16):
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "split.npz", **split)
    torch.manual_seed(args.seed)
    model = ProtoTabEdge(batches.archive.num_classes, args.window).to(batches.device)
    best_epoch = None
    if args.checkpoint is None:
        best_epoch = fit(model, batches, split, out, args, bf16)
    checkpoint = args.checkpoint or out / "best.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    test, predictions = evaluate(model, batches, split["test"], args.eval_batch_size, bf16)
    np.savez_compressed(out / "test.npz", **predictions)
    result = {
        "classes": model.num_classes, "window": args.window, "seed": args.seed,
        "parameters": sum(p.numel() for p in model.parameters()), "macs_per_flow": model.macs(),
        "device": str(batches.device), "precision": "bf16" if bf16 else "fp32",
        "epochs": 0 if args.checkpoint else args.epochs, "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size, "best_epoch": best_epoch,
        "counts": {key: len(ids) for key, ids in split.items()}, "test": test,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(out, json.dumps(test), flush=True)
    return test


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fold", choices=("0", "1", "2", "all"), default="0")
    group.add_argument("--split", type=Path, help="NPZ with train, val and test row IDs")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate only on the selected test set")
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--seed", type=int, default=999)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default to CUDA when available")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--preload", action="store_true", help="Cache the compact tensors on device")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.eval_batch_size, args.epochs, args.window) < 1:
        parser.error("Batch sizes, epochs and window must be positive")
    if args.checkpoint and args.fold == "all":
        parser.error("Select the test split corresponding to this checkpoint")
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    supports_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if args.precision == "bf16" and not supports_bf16:
        parser.error("BF16 requires a compatible CUDA device")
    bf16 = supports_bf16 and args.precision != "fp32"
    torch.backends.cuda.matmul.allow_tf32 = False

    archive = FlowArchive(args.features, args.labels, args.window)
    batches = Batches(archive, device, args.preload)
    if args.fold == "all":
        args.out.mkdir(parents=True, exist_ok=False)
        scores = []
        for fold in range(3):
            split = make_split(archive.y, fold, args.seed)
            scores.append(run_fold(args, batches, split, args.out / f"fold{fold}", bf16))
        summary = {}
        for name in scores[0]:
            values = [score[name] for score in scores]
            summary[name] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1))}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    else:
        split = (load_split(args.split, len(archive)) if args.split
                 else make_split(archive.y, int(args.fold), args.seed))
        run_fold(args, batches, split, args.out, bf16)


if __name__ == "__main__":
    main()
