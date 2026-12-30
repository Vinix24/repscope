"""Model paths and the single, explicit network entry point."""

import hashlib
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

MODEL_NAME = "pose_landmarker_full.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_full/float16/1/pose_landmarker_full.task")
# Revision 1 as served by Google (MD5 matched against the storage header). The two
# networks inside have the same CRC-32 as those in the litert-community copy.
MODEL_SHA256 = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def model_path(path=None):
    if path is not None:
        return Path(path).expanduser()
    return Path.home() / ".cache" / "repscope" / MODEL_NAME


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download_model(path=None, expected=None):
    """Fetch the pinned revision. Bytes that do not match the pin are discarded."""
    from urllib.request import urlopen

    expected = expected or os.environ.get("REPSCOPE_MODEL_SHA256") or MODEL_SHA256
    if not re.fullmatch(r"[a-fA-F0-9]{64}", expected):
        raise ValueError("The expected SHA-256 must be 64 hexadecimal characters")
    dest = model_path(path)
    if dest.exists():
        if sha256(dest) == expected.lower():
            return dest
        raise FileExistsError("A different file exists at the requested destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            with urlopen(MODEL_URL, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    output.write(block)
            output.close()
            if sha256(temporary) != expected.lower():
                raise ValueError("Model SHA-256 mismatch. Download discarded.")
            temporary.replace(dest)
        finally:
            temporary.unlink(missing_ok=True)
    return dest
