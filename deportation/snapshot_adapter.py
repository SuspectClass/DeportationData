"""This project's report registry in the library's snapshot adapter.

`project_snapshot.ProjectSnapshotAdapter` adds what only this project's runs need.
"""
from civic_notebook_tools.snapshot.adapter import RegistrySnapshotAdapter

from .config import Registry


class SnapshotAdapter(RegistrySnapshotAdapter):
    registry_class = Registry
