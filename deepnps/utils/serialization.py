"""Pickle helpers for DeepNPS and historical model artifacts."""

import importlib
import pickle
import sys
from typing import Any, BinaryIO


_LEGACY_PACKAGE = "molecule" + "_generation"
_CURRENT_PACKAGE = "deepnps"
_TENSORFLOW_MODULE_ALIASES = {
    # Checkpoints created with newer TensorFlow releases use the reorganised
    # trackable namespace. TensorFlow 2.9 exposes the same classes here.
    "tensorflow.python.trackable.data_structures": (
        "tensorflow.python.training.tracking.data_structures"
    ),
}


class DeepNPSUnpickler(pickle.Unpickler):
    """Map historical package paths to their DeepNPS equivalents."""

    def find_class(self, module: str, name: str) -> Any:
        if module == _LEGACY_PACKAGE or module.startswith(_LEGACY_PACKAGE + "."):
            module = _CURRENT_PACKAGE + module[len(_LEGACY_PACKAGE) :]
        module = _TENSORFLOW_MODULE_ALIASES.get(module, module)
        return super().find_class(module, name)


def load_compatible_pickle(file_handle: BinaryIO) -> Any:
    """Load a pickle written by either DeepNPS or the historical package."""
    return DeepNPSUnpickler(file_handle).load()


def register_standard_pickle_aliases() -> None:
    """Make historical TensorFlow pickles readable by third-party loaders.

    Some tf2-gnn utilities call :func:`pickle.load` internally, so they cannot
    use :class:`DeepNPSUnpickler` directly. Register only the narrowly scoped
    TensorFlow module aliases required by the bundled checkpoints.
    """
    for old_module, current_module in _TENSORFLOW_MODULE_ALIASES.items():
        try:
            current = importlib.import_module(current_module)
            current_parent = importlib.import_module(current_module.rsplit(".", 1)[0])
        except ImportError:
            continue
        old_parent = old_module.rsplit(".", 1)[0]
        sys.modules.setdefault(old_parent, current_parent)
        sys.modules.setdefault(old_module, current)


register_standard_pickle_aliases()
