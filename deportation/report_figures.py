"""Notebook figure helpers adapted from FlockData's ``flock.plots`` module.

This local copy avoids a runtime dependency on the separate FlockData project
and can later move into a shared report library.
"""

from pathlib import Path
import re

from IPython.display import display
import matplotlib.pyplot as plt


class FigureManager:
    """Number, save, display, and close a notebook figure."""

    def __init__(self, export_dir, *, number_figures=True):
        self.export_dir = Path(export_dir)
        self.number_figures = number_figures
        self.number = 0

    def render(self, fig, name):
        """Optionally number the title, then save and display by semantic name."""
        if self.number_figures:
            self.number += 1
            title_artist = fig._suptitle or next(
                (axis.title for axis in fig.axes if axis.get_title()), None)
            if title_artist is None:
                raise ValueError(f'Figure {name!r} has no title to number')
            title = re.sub(r'^Figure\s+\d+\.\s*', '', title_artist.get_text())
            title_artist.set_text(f'Figure {self.number}. {title}')
        image_name = f'{name}.png'
        self.export_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.export_dir / image_name, dpi=180, bbox_inches='tight')
        display(fig, metadata={'filename': image_name})
        plt.close(fig)
