"""Ragged request scheduling for a V4-Pro decoder with device-resident KV slots."""

from collections import deque
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from itertools import batched
from threading import Lock
from typing import NamedTuple

import numpy as np

from model_zoo.deepseek_v4 import EXPERTS, HIDDEN, STREAMS

_STATE = (STREAMS, HIDDEN)
_VOCAB_SIZE = 129_280


def _index(value, limit, name):
    if not (type(value) is int or isinstance(value, np.integer)) or not 0 <= value < limit:
        raise ValueError(f"Expected an integer {name} in [0, {limit})")
    return int(value)


def _vector(values, size):
    if isinstance(values, np.ndarray):
        return values.shape == (size,)
    return isinstance(values, Sequence) and not isinstance(values, (str, bytes)) and len(values) == size


def _row(ids):
    if not _vector(ids, 6):
        raise ValueError("Expected six expert indices per hash row")
    row = tuple(_index(i, EXPERTS, "expert index") for i in ids)
    if len(set(row)) != 6:
        raise ValueError("Expected six distinct expert indices per hash row")
    return row


def _request_id(key):
    if type(key) not in (str, int):
        raise ValueError("Expected a string or integer request ID")


class _Token(NamedTuple):
    slot: int
    position: int
    state: np.ndarray
    row: tuple[int, ...]
    decode: bool


def _interleave(active):
    """Emit one row per active request each round, preserving causal order."""
    while active:
        key, slot, position, decode, stream = active.popleft()
        item = next(stream, None)
        if item is None:
            continue
        state, row, destination = item
        yield key, destination, _Token(slot, position, np.ascontiguousarray(state), row, decode)
        active.append((key, slot, position + 1, decode, stream))


class Requests:
    """Keep independent cache positions and map current token IDs to expert rows."""

    def __init__(self, ids, *, max_requests, max_length, batch_size):
        if any(type(limit) is not int or limit < 1 for limit in (max_requests, max_length, batch_size)):
            raise ValueError("max_requests, max_length and batch_size must be positive integers")
        self._batch_size = batch_size
        self._max_requests = max_requests
        self._max_length = max_length
        self._requests = {}  # request ID -> (device slot, next token position)
        self._lock = Lock()
        if isinstance(ids, Mapping):
            if not ids:
                raise ValueError("Expected a nonempty token-to-expert mapping")
            self._rows = {_index(token, _VOCAB_SIZE, "token ID"): _row(row) for token, row in ids.items()}
            self.experts = tuple(sorted({i for row in self._rows.values() for i in row}))
        else:
            self._rows = None
            self._default_row = _row(ids)
            self.experts = tuple(sorted(self._default_row))

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Another decoder operation is in progress")
        try:
            yield
        finally:
            self._lock.release()

    @property
    def lengths(self):
        """Return the number of cached tokens for each live request."""
        with self._exclusive():
            return {key: length for key, (_, length) in self._requests.items()}

    def release(self, request_id):
        """Free a slot. The next request using it starts at position zero."""
        with self._exclusive():
            _request_id(request_id)
            if self._requests.pop(request_id, None) is None:
                raise ValueError(f"Unknown request {request_id!r}")

    def prefill(self, inputs, *, token_ids=None):
        """Append a nonempty [tokens, 4, 7168] prompt or chunk per request."""
        return self._submit(inputs, token_ids, "prefill")

    def decode(self, inputs, *, token_ids=None):
        """Append one [4, 7168] current token per selected live request."""
        return self._submit(inputs, token_ids, "decode")

    def step(self, inputs, *, token_ids=None):
        """Mix prefill chunks and single-token decode states, keyed by request ID."""
        return self._submit(inputs, token_ids, "step")

    def decode_loop(self, inputs, *, max_steps, next_step, token_ids=None):
        """Yield up to max_steps mixed prefill/decode results.

        Between iterations next_step(outputs) supplies (inputs, token_ids)
        for the next step, or None to stop. The caller handles sampling and
        produces the next residual states. The callback may omit finished
        requests, release slots, resume a request or start a new prompt.
        """
        if type(max_steps) is not int or max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")
        if not callable(next_step):
            raise TypeError("next_step must be callable")
        for index in range(max_steps):
            outputs = self.step(inputs, token_ids=token_ids)
            yield outputs
            if index + 1 == max_steps:
                break
            following = next_step(outputs)
            if following is None:
                break
            if not isinstance(following, tuple) or len(following) != 2:
                raise TypeError("next_step must return (inputs, token_ids) or None")
            inputs, token_ids = following

    def _token_row(self, token):
        token = _index(token, _VOCAB_SIZE, "token ID")
        if self._rows is None:
            return self._default_row
        if token not in self._rows:
            raise ValueError(f"No expert row for token ID {token}")
        return self._rows[token]

    def _submit(self, inputs, token_ids, mode):
        with self._exclusive():
            if not isinstance(inputs, Mapping) or not inputs:
                raise ValueError("Expected a nonempty mapping of requests to residual states")
            if token_ids is None:
                if self._rows is not None:
                    raise ValueError("token_ids are required for token-dependent expert routing")
            elif not isinstance(token_ids, Mapping) or token_ids.keys() != inputs.keys():
                raise ValueError("token_ids must have the same request IDs as inputs")

            # Validate all positions and hash rows before the first cache write.
            occupied = {slot for slot, _ in self._requests.values()}
            free = (slot for slot in range(self._max_requests) if slot not in occupied)
            active, results = deque(), {}
            count = 0
            for key, x in inputs.items():
                _request_id(key)
                if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape[-2:] != _STATE:
                    raise ValueError(f"Expected float32 states ending in {_STATE} for request {key!r}")
                decode = x.ndim == 2
                if decode and mode != "prefill":
                    if key not in self._requests:
                        raise ValueError(f"Prefill request {key!r} before decoding")
                    states = x[None]
                elif x.ndim == 3 and len(x) and mode != "decode":
                    states = x
                else:
                    raise ValueError(f"Invalid {mode} shape {x.shape} for request {key!r}")

                if key in self._requests:
                    slot, position = self._requests[key]
                else:
                    slot, position = next(free, None), 0
                    if slot is None:
                        raise ValueError("No free KV slot. Release a request before adding another")
                if position + len(states) > self._max_length:
                    raise ValueError(f"Request {key!r} exceeds max_length={self._max_length}")

                if token_ids is None:
                    rows = [self._default_row] * len(states)
                else:
                    tokens = (token_ids[key],) if decode else token_ids[key]
                    if not _vector(tokens, len(states)):
                        raise ValueError(f"Expected one token ID per state for request {key!r}")
                    rows = [self._token_row(token) for token in tokens]

                output = np.empty(states.shape, dtype=np.float32)
                results[key] = output[0] if decode else output
                active.append((key, slot, position, decode, zip(states, rows, output, strict=True)))
                count += len(states)

            # When multiple launches are needed, serve waiting decodes first.
            # A stable sort keeps the original order among requests of each kind.
            if count > self._batch_size:
                active = deque(sorted(active, key=lambda entry: not entry[3]))
            for batch in batched(_interleave(active), self._batch_size):
                keys, destinations, tokens = zip(*batch)
                values = self._run_batch(tokens)
                for key, destination, token, value in zip(keys, destinations, tokens, values, strict=True):
                    destination[:] = value
                    self._requests[key] = token.slot, token.position + 1
            return results

    def _run_batch(self, tokens):
        """Run one launch of at most batch_size rows and return [rows, 4, 7168]."""
        raise NotImplementedError
