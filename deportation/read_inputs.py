"""The library's `InputFiles`, with this project's input sources table as the one a guide lists from."""
from civic_notebook_tools.provenance.input_files import InputFiles

from .config import SOURCES_FILE


class ReadInputs(InputFiles):
    def sources_markdown(self, table: str = SOURCES_FILE) -> str:
        """A Markdown list of the files read so far and where each came from."""
        return super().sources_markdown(table)
