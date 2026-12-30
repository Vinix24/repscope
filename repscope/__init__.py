"""repscope: local exercise analysis."""

from .api import analyse
from .catalog import exercises
from .report import VERSION as __version__

__all__ = ["analyse", "exercises", "__version__"]
