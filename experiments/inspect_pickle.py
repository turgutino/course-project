"""Safe look into a pickle file of untrusted origin: a restricted unpickler that allows only plain containers, numbers and numpy array reconstruction.
Anything else raises (so no arbitrary code can run). Prints the structure (types, keys, shapes, a few values).
Usage: python -I experiments/inspect_pickle.py <path.pkl> [max_items]
"""
import io
import pickle
import sys

ALLOWED = {
    ("builtins", "list"), ("builtins", "dict"), ("builtins", "set"), ("builtins", "tuple"), ("builtins", "frozenset"), ("builtins", "slice"),
    ("builtins", "int"), ("builtins", "float"), ("builtins", "str"), ("builtins", "bytes"), ("builtins", "bool"), ("builtins", "complex"),
    ("collections", "OrderedDict"), ("collections", "defaultdict"),
    ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"), ("numpy", "float32"), ("numpy", "float64"),
    ("numpy", "int64"), ("numpy", "int32"), ("numpy", "bool_"), ("numpy", "bool"),
}


class Safe(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def describe(x, depth=0, maxd=3, maxitems=5):
    pad = "  " * depth
    t = type(x).__name__
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        print(f"{pad}{t} shape={x.shape} dtype={x.dtype}")
    elif isinstance(x, dict):
        print(f"{pad}dict with {len(x)} keys")
        if depth < maxd:
            for i, (k, v) in enumerate(x.items()):
                if i >= maxitems:
                    print(f"{pad}  ...")
                    break
                print(f"{pad}  key {k!r}:")
                describe(v, depth + 2, maxd, maxitems)
    elif isinstance(x, (list, tuple)):
        print(f"{pad}{t} of length {len(x)}")
        if depth < maxd and len(x) > 0:
            describe(x[0], depth + 1, maxd, maxitems)
    else:
        r = repr(x)
        print(f"{pad}{t}: {r[:150]}")


if __name__ == "__main__":
    path = sys.argv[1]
    with open(path, "rb") as f:
        obj = Safe(f).load()
    describe(obj, 0, 4, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
