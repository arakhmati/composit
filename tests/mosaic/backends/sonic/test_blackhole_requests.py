"""Exercise ragged scheduling without a compiler, simulator or model weights."""

import numpy as np
import pytest

from mosaic.backends.sonic.blackhole_requests import Requests

A = (0, 1, 2, 3, 4, 5)
B = (383, 4, 3, 2, 1, 0)


def _chunk(*values):
    # The worker must also accept noncontiguous views from the caller.
    return np.broadcast_to(np.array(values, dtype=np.float32)[:, None, None], (len(values), 4, 7168))


class Recorder(Requests):
    def __init__(self, ids=A, *, max_requests=2, max_length=4, batch_size=4):
        super().__init__(ids, max_requests=max_requests, max_length=max_length, batch_size=batch_size)
        self.batches = []
        self.decode_flags = []

    @property
    def calls(self):
        return [row for batch in self.batches for row in batch]

    def _run_batch(self, tokens):
        assert all(t.state.flags.c_contiguous for t in tokens)
        self.batches.append([(t.slot, t.position, t.state[0, 0], t.row) for t in tokens])
        self.decode_flags.append([t.decode for t in tokens])
        return np.stack([t.state + t.position for t in tokens])


def test_ragged_prefill_and_mixed_step():
    requests = Recorder({8: A, 9: np.array(B)})
    assert requests.experts == (*A, 383)
    prompts = {"a": _chunk(11, 12, 13), 7: _chunk(21)}
    output = requests.prefill(prompts, token_ids={"a": [8, 9, 8], 7: [9]})
    assert requests.calls == [(0, 0, 11, A), (1, 0, 21, B), (0, 1, 12, B), (0, 2, 13, A)]
    np.testing.assert_array_equal(output["a"], _chunk(11, 13, 15), strict=True)
    np.testing.assert_array_equal(output[7], prompts[7], strict=True)

    # Reorder the active batch and mix chunked prefill with one decode.
    output = requests.step({7: _chunk(22, 23), "a": _chunk(14)[0]}, token_ids={7: np.array([8, 9]), "a": 9})
    assert requests.calls[4:] == [(1, 1, 22, A), (0, 3, 14, B), (1, 2, 23, B)]
    assert requests.lengths == {"a": 4, 7: 3}
    np.testing.assert_array_equal(output[7], _chunk(23, 25), strict=True)
    np.testing.assert_array_equal(output["a"], _chunk(17)[0], strict=True)

    requests.decode({7: _chunk(24)[0]}, token_ids={7: np.int32(8)})
    assert requests.calls[-1] == (1, 3, 24, A)
    assert [len(batch) for batch in requests.batches] == [4, 3, 1]
    assert requests.decode_flags == [[False] * 4, [False, True, False], [True]]
    assert requests.lengths == {"a": 4, 7: 4}


def test_release_and_reuse_of_slots():
    requests = Recorder(B)
    requests.prefill({1: _chunk(1), 2: _chunk(2, 3)})
    requests.lengths.clear()
    assert requests.lengths == {1: 1, 2: 2}
    with pytest.raises(ValueError, match="slot"):
        requests.prefill({3: _chunk(3)})
    requests.release(1)
    with pytest.raises(ValueError, match="Unknown"):
        requests.release(1)
    requests.step({2: _chunk(4)[0], 3: _chunk(5)})
    assert requests.calls[-2:] == [(1, 2, 4, B), (0, 0, 5, B)]
    assert requests.lengths == {2: 3, 3: 1}


def test_reject_batch_before_any_dispatch():
    requests = Recorder({8: A}, max_length=2)
    requests.prefill({"a": _chunk(1)}, token_ids={"a": [8]})
    valid = _chunk(2, 3)
    for states, ids in [
        (valid, [8, 999]),  # missing last hash row
        (valid, [8]),
        (valid, [8, True]),
        (valid, [8, 129280]),
        (_chunk(2)[0], 8),  # decode without a prefill
        (_chunk(), []),
        (_chunk(2, 3, 4), [8, 8, 8]),
        (valid.astype(np.float64), [8, 8]),
        (valid[:, :3], [8, 8]),
    ]:
        with pytest.raises(ValueError):
            requests.step({"a": _chunk(9)[0], "b": states}, token_ids={"a": 8, "b": ids})
    with pytest.raises(ValueError, match="max_length"):
        requests.prefill({"a": valid}, token_ids={"a": [8, 8]})
    with pytest.raises(ValueError, match="slot"):
        requests.prefill({"b": _chunk(2), "c": _chunk(3)}, token_ids={"b": [8], "c": [8]})
    with pytest.raises(ValueError, match="token_ids"):
        requests.decode({"a": _chunk(2)[0]})
    with pytest.raises(ValueError, match="token_ids"):
        requests.decode({"a": _chunk(2)[0]}, token_ids={"b": 8})
    assert requests.calls == [(0, 0, 1, A)]
    assert requests.lengths == {"a": 1}


@pytest.mark.parametrize("ids", [{}, {129280: A}, {0: A[:-1]}, (0, 1, 2, 3, 4, 0), (*A[:-1], 384), (*A[:-1], 5.0)])
def test_invalid_expert_rows(ids):
    with pytest.raises(ValueError):
        Recorder(ids)


def test_invalid_modes_and_overlapping_calls():
    requests = Recorder()
    with pytest.raises(ValueError):
        requests.prefill({"a": _chunk(1)[0]})
    with pytest.raises(ValueError):
        requests.decode({"a": _chunk(1)})
    with pytest.raises(ValueError):
        requests.step({})
    with requests._exclusive(), pytest.raises(RuntimeError, match="in progress"):
        requests.prefill({"a": _chunk(1)})
    assert requests.calls == []


def test_oversubscribed_decodes_and_long_prompts():
    requests = Recorder(max_requests=4, max_length=8, batch_size=3)
    requests.prefill({"a": _chunk(1), "b": _chunk(2)})
    inputs = {"c": _chunk(11, 12, 13, 14, 15), "d": _chunk(21), "b": _chunk(31)[0], "a": _chunk(41)[0]}
    output = requests.step(inputs)
    assert list(output) == list(inputs)
    assert requests.batches[1:] == [
        [(1, 1, 31, A), (0, 1, 41, A), (2, 0, 11, A)],
        [(3, 0, 21, A), (2, 1, 12, A), (2, 2, 13, A)],
        [(2, 3, 14, A), (2, 4, 15, A)],
    ]
    assert requests.decode_flags[1:] == [[True, True, False], [False] * 3, [False] * 2]
    np.testing.assert_array_equal(output["c"], _chunk(11, 13, 15, 17, 19), strict=True)
    np.testing.assert_array_equal(output["a"], _chunk(42)[0], strict=True)
    assert requests.lengths == {"a": 2, "b": 2, "c": 5, "d": 1}


def test_batch_failure_commits_only_completed_rows(monkeypatch):
    requests = Recorder(batch_size=2)
    run_batch = requests._run_batch

    def fail_second(tokens):
        if requests.batches:
            raise RuntimeError("worker failed")
        return run_batch(tokens)

    monkeypatch.setattr(requests, "_run_batch", fail_second)
    with pytest.raises(RuntimeError, match="worker failed"):
        requests.prefill({1: _chunk(1, 2, 3), 2: _chunk(4, 5)})
    assert requests.lengths == {1: 1, 2: 1}


def test_decode_loop_reorders_pauses_and_reuses_slots():
    requests = Recorder({8: A, 9: B}, batch_size=3)
    seen = []

    def advance(outputs):
        seen.append(tuple(outputs))
        if len(seen) == 1:
            return {"a": outputs["a"][-1], "b": _chunk(10, 20)}, {"a": 9, "b": [9, 8]}
        if len(seen) == 2:
            return {"b": outputs["b"][-1]}, {"b": 9}
        if len(seen) == 3:
            requests.release("b")
            return {"c": _chunk(30), "a": _chunk(5)[0]}, {"c": [9], "a": 8}
        return None

    loop = requests.decode_loop({"a": _chunk(1)}, token_ids={"a": [8]}, max_steps=8, next_step=advance)
    assert not requests.calls
    outputs = list(loop)
    assert seen == [("a",), ("a", "b"), ("b",), ("c", "a")]
    assert [len(batch) for batch in requests.batches] == [1, 3, 1, 2]
    assert requests.batches[1] == [(0, 1, 1, B), (1, 0, 10, B), (1, 1, 20, A)]
    assert requests.batches[-1] == [(1, 0, 30, B), (0, 2, 5, A)]
    np.testing.assert_array_equal(outputs[2]["b"], _chunk(23)[0], strict=True)
    np.testing.assert_array_equal(outputs[3]["a"], _chunk(7)[0], strict=True)
    assert requests.lengths == {"a": 3, "c": 1}


def test_decode_loop_bound_and_validation():
    requests = Recorder()
    calls = []

    def advance(outputs):
        calls.append(outputs)
        return {"a": _chunk(9)[0]}, None

    prompts = {"a": _chunk(5)}
    for limit in (-1, True, 1.5):
        with pytest.raises(ValueError, match="max_steps"):
            list(requests.decode_loop(prompts, max_steps=limit, next_step=advance))
    with pytest.raises(TypeError, match="next_step"):
        list(requests.decode_loop(prompts, max_steps=2, next_step=None))
    assert not list(requests.decode_loop(prompts, max_steps=0, next_step=advance))
    assert not requests.calls
    stream = requests.decode_loop(prompts, max_steps=2, next_step=advance)
    first = next(stream)
    assert not calls
    assert len(list(stream)) == 1
    assert len(calls) == 1 and calls[0] is first
    assert requests.lengths == {"a": 2}


@pytest.mark.parametrize("size", [False, 0, -1, 1.5])
def test_invalid_batch_size(size):
    with pytest.raises(ValueError, match="batch_size"):
        Recorder(batch_size=size)
