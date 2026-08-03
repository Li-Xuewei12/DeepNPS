import sys

# Historical checkpoints and preprocessed trace files may contain pickle
# references to the package name used by the upstream implementation. Keep an
# internal import alias solely so those artifacts remain readable after the
# public package and CLI were renamed to ``deepnps``.
_LEGACY_PACKAGE_NAME = "molecule" + "_generation"
sys.modules.setdefault(_LEGACY_PACKAGE_NAME, sys.modules[__name__])

from deepnps.version import __version__  # noqa: E402
from deepnps.wrapper import (  # noqa: E402
    ModelWrapper,
    VaeWrapper,
    GeneratorWrapper,
    load_model_from_directory,
)

__all__ = [
    "__version__",
    "ModelWrapper",
    "VaeWrapper",
    "GeneratorWrapper",
    "load_model_from_directory",
]
