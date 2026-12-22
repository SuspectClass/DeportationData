# Copied from ScottDataNotebookTemplate on 2026-12-21, unchanged apart from this header.
# https://github.com/SuspectClass/ScottDataNotebookTemplate/blob/2b60bbf413791487b421e2c86ce54b7eace69ef5/src/notebook_project/storage/__init__.py
"""Copy report inputs and outputs to and from named storage hosts, with version history."""

from .base import (
    Entry,
    InvalidPath,
    NotFound,
    Storage,
    StorageError,
    Version,
    VersioningUnsupported,
)
from .local import LocalStorage
from .publication import (
    MANIFEST,
    PUBLICATION,
    PublishError,
    PublishResult,
    RollbackResult,
    history,
    plan_folder,
    publish,
    read_publication,
    rollback,
    verify,
)

__all__ = [
    "Entry", "InvalidPath", "LocalStorage", "MANIFEST", "NotFound", "PUBLICATION", "PublishError",
    "PublishResult", "RollbackResult", "Storage", "StorageError", "Version", "VersioningUnsupported",
    "history", "plan_folder", "publish", "read_publication", "rollback", "verify",
]
