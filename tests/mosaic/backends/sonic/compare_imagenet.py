"""Compare Sonic and TTNN on the same ordered ImageNet images.

Supply one or more aligned .npy batches per option. Each logits row uses
ImageNet-1k class order. Lower class indices win exact ties. Exit status 1
means Sonic scored below TTNN on top-1, top-5 or mean per-image Pearson
correlation with the reference. With --require-exact, different logit
bits also fail. Invalid inputs return status 2.
"""

import argparse
import json

import numpy as np


def _load(path):
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if isinstance(data, np.lib.npyio.NpzFile):
        data.close()
        raise ValueError(f"Expected a single .npy array in {path}")
    return data


def _predictions(name, logits):
    if logits.dtype.kind not in "iuf" or not np.isfinite(logits).all():
        raise ValueError(f"{name} requires finite real logits")
    scores = logits.astype(np.float64)
    top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
    # Normalize each image separately. Scale first to avoid overflow
    # when centering logits and computing the squared norm.
    scale = np.abs(scores).max(axis=1, keepdims=True)
    scores /= np.where(scale == 0, 1, scale)
    scores -= scores.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(scores, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError(f"{name} has an undefined correlation (constant logits)")
    return top, scores / norm


def _scores(sonic, ttnn, reference, labels, *, require_exact):
    if labels.ndim != 1 or not labels.size or labels.dtype.kind not in "iu":
        raise ValueError("Expected a nonempty vector of integer labels")
    if np.any((labels < 0) | (labels >= 1000)):
        raise ValueError("Expected ImageNet labels in [0, 999]")
    for name, logits in (("sonic", sonic), ("ttnn", ttnn), ("reference", reference)):
        if logits.shape != (labels.size, 1000):
            raise ValueError(f"Expected {name} logits of shape ({labels.size}, 1000), got {logits.shape}")

    if require_exact and sonic.dtype != ttnn.dtype:
        raise ValueError("Bitwise comparison requires Sonic and TTNN logits with the same dtype")

    # Bound sorting and normalization scratch space for full validation sets.
    for start in range(0, len(labels), 256):
        rows = slice(start, start + 256)
        truth = labels[rows, None]
        baseline, unit = _predictions("reference", reference[rows])
        block = {"reference": {"top1": baseline[:, 0] == truth[:, 0], "top5": (baseline == truth).any(axis=1)}}
        for name, logits in (("sonic", sonic), ("ttnn", ttnn)):
            top, normalized = _predictions(name, logits[rows])
            block[name] = {
                "top1": top[:, 0] == truth[:, 0],
                "top5": (top == truth).any(axis=1),
                "top1_agreement": top[:, 0] == baseline[:, 0],
                "mean_pcc": np.clip((normalized * unit).sum(axis=1), -1, 1),
            }
        if require_exact:
            # Compare bytes to distinguish signed zeros. Keep scratch
            # limited to one block even with a memory-mapped dataset.
            def bits(x):
                return np.ascontiguousarray(x[rows]).view(np.uint8).reshape(-1, 1000, x.dtype.itemsize)

            block["matching_logits"] = np.all(bits(sonic) == bits(ttnn), axis=-1).sum(axis=1)
        yield block


def compare(batches, *, require_exact=False):
    """Summarize aligned batches of (Sonic, TTNN, reference, labels) arrays."""
    blocks = [block for batch in batches for block in _scores(*batch, require_exact=require_exact)]
    if not blocks:
        raise ValueError("At least one batch is required")
    matching = sum(int(block.pop("matching_logits").sum()) for block in blocks) if require_exact else None
    scores = {
        name: {key: np.concatenate([block[name][key] for block in blocks]) for key in metrics}
        for name, metrics in blocks[0].items()
    }
    report = {name: {key: float(values.mean()) for key, values in metrics.items()} for name, metrics in scores.items()}
    report["images"] = len(scores["sonic"]["top1"])
    report["paired"] = {}
    for key in ("top1", "top5"):
        a, b = scores["sonic"][key], scores["ttnn"][key]
        report["paired"][key] = {
            "sonic_wins": int((a & ~b).sum()),
            "sonic_losses": int((~a & b).sum()),
            "both_correct": int((a & b).sum()),
            "both_wrong": int((~a & ~b).sum()),
        }
    report["regressions"] = [k for k in ("top1", "top5", "mean_pcc") if report["sonic"][k] < report["ttnn"][k]]
    if require_exact:
        report["matching_logits"] = matching
        report["total_logits"] = report["images"] * 1000
        if matching != report["total_logits"]:
            report["regressions"].append("bitwise")
    report["passed"] = not report["regressions"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sonic", "ttnn", "reference", "labels"):
        shape = "N integer labels" if name == "labels" else "N × 1000 logits"
        parser.add_argument(f"--{name}", required=True, nargs="+", metavar="FILE", help=shape + " per file")
    parser.add_argument("--require-exact", action="store_true", help="Require bitwise identical Sonic and TTNN logits")
    args = parser.parse_args(argv)
    if len({len(paths) for paths in (args.sonic, args.ttnn, args.reference, args.labels)}) != 1:
        parser.error("Supply the same number of aligned .npy batches for every option")
    try:
        paths = zip(args.sonic, args.ttnn, args.reference, args.labels, strict=True)
        report = compare((tuple(map(_load, batch)) for batch in paths), require_exact=args.require_exact)
    except (ValueError, OSError, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
