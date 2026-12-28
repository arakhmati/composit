import json

import numpy as np
import pytest

from .compare_imagenet import compare, main


def logits(*winners):
    scores = np.zeros((len(winners), 1000), dtype=np.float32)
    scores[np.arange(len(winners)), winners] = 1
    return scores


def test_paired_counts_and_agreement():
    a, b = logits(9, 7, 9, 7), logits(7, 9, 9, 7)
    report = compare([(a, b, a, np.full(4, 9))])
    assert report["passed"]
    assert report["reference"] == {"top1": 0.5, "top5": 0.5}
    assert report["sonic"]["top1_agreement"] == 1
    assert report["ttnn"]["top1_agreement"] == 0.5
    for counts in report["paired"].values():
        assert counts == {"sonic_wins": 1, "sonic_losses": 1, "both_correct": 1, "both_wrong": 1}


def test_stable_top1_and_top5_ties():
    scores = logits(2, 2, 2)
    scores[:, 2:8] = 1
    report = compare([(scores, scores, scores, np.array([2, 6, 7]))])
    assert report["passed"]
    assert report["sonic"]["top1"] == 1 / 3
    assert report["sonic"]["top5"] == 2 / 3


def test_pcc_is_per_image_and_weighted_across_batches():
    ref = logits(1, 2, 3)
    a = ref.copy()
    a[0] *= -100
    labels = np.array([1, 2, 3])
    report = compare([(a[s], a[s], ref[s], labels[s]) for s in (slice(1), slice(1, 3))])
    assert report["images"] == 3
    assert report["sonic"]["mean_pcc"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("regression", ["top1", "top5", "mean_pcc", None])
def test_cli_exit_status(tmp_path, capsys, regression):
    a, b = logits(1), logits(1)
    if regression == "top1":
        a[0, 9], b[0, 9] = 0.5, 2
    elif regression == "top5":
        b[0, 9] = 0.5
    elif regression == "mean_pcc":
        a[0, 8] = 0.5
    ref = b if regression == "mean_pcc" else a
    args = []
    for key, array in dict(sonic=a, ttnn=b, reference=ref, labels=np.array([9])).items():
        path = tmp_path / f"{key}.npy"
        np.save(path, array)
        args.extend([f"--{key}", str(path)])
    assert main(args) == int(regression is not None)
    assert json.loads(capsys.readouterr().out)["regressions"] == ([regression] if regression else [])


def test_cli_rejects_unaligned_batches(capsys):
    with pytest.raises(SystemExit) as error:
        main(["--sonic", "a", "b", "--ttnn", "a", "--reference", "a", "--labels", "a"])
    assert error.value.code == 2
    assert "same number" in capsys.readouterr().err


@pytest.mark.parametrize("labels", [[], [1.5], [-1], [1000], [[1]], [1, 2]])
def test_invalid_labels(labels):
    a = logits(1)
    with pytest.raises(ValueError):
        compare([(a, a, a, np.array(labels))])


@pytest.mark.parametrize("invalid", [np.zeros((1, 999)), np.ones((1, 1000)), logits(1) + np.nan, logits(1) + np.inf])
def test_invalid_logits(invalid):
    a = logits(1)
    with pytest.raises(ValueError):
        compare([(a, a, invalid, np.array([1]))])


def test_exact_logits_across_blocks_and_batches():
    a = logits(*([1] * 257))
    b = a.copy()
    b[-1, 0] = -0.0
    batch = (a, b, a, np.ones(257, dtype=np.int64))
    assert compare([batch])["passed"]
    result = compare([batch, batch], require_exact=True)
    assert result["matching_logits"] == 514000 - 2
    assert result["regressions"] == ["bitwise"]
    assert not result["passed"]
    with pytest.raises(ValueError, match="same dtype"):
        compare([(a, b.astype(np.float64), a, batch[-1])], require_exact=True)


def test_exact_cli(tmp_path, capsys):
    a = logits(1)
    np.save(tmp_path / "scores.npy", a)
    np.save(tmp_path / "labels.npy", np.array([1]))
    path = str(tmp_path / "scores.npy")
    assert (
        main(
            [
                "--sonic",
                path,
                "--ttnn",
                path,
                "--reference",
                path,
                "--labels",
                str(tmp_path / "labels.npy"),
                "--require-exact",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["matching_logits"] == 1000
