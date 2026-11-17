import os
from typing import Optional

IGNIS_VERSION = "1.1.6"
BUILD_ID_LENGTH = 7


def build_id() -> Optional[str]:
    sha = os.getenv("GIT_SHA", "").strip()
    return sha[:BUILD_ID_LENGTH] or None
