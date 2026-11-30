"""Load a pickle that should hold only plain data and NumPy arrays.

PoseLift ships its poses as .pkl files from a shared Google Drive folder. Unpickling runs
whatever the file asks for, so a plain pickle.load on a downloaded file is a code execution
risk. This loader only rebuilds builtin containers and NumPy arrays and refuses any other
class, which is enough for PoseLift.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any

_ALLOWED = {
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "complex"),
    ("builtins", "bool"),
    ("builtins", "str"),
    ("builtins", "bytes"),
    ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class UnsafePickle(pickle.UnpicklingError):
    pass


class _Restricted(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED:
            return super().find_class(module, name)
        raise UnsafePickle(f"refusing to load {module}.{name} from a pickle; only plain data and NumPy arrays are allowed")


def loads(data: bytes) -> Any:
    return _Restricted(io.BytesIO(data)).load()


def load(path: Path | str) -> Any:
    return loads(Path(path).read_bytes())
