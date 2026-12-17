import pickle
import zlib


def deterministic_hash(obj):
    # Keep graph hashes stable across Python's change of default pickle protocol.
    return zlib.adler32(pickle.dumps(obj, protocol=4))
