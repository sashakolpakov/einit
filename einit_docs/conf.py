"""Sphinx configuration. Import the version from the checkout being built."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from einit import __version__

project = "einit"
author = "Alexander Kolpakov, Michael Werman, Judah Levin"
copyright = "2024–2026, " + author
version = release = __version__
extensions = [
    "sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.doctest",
    "sphinx.ext.viewcode", "sphinx.ext.mathjax", "sphinx.ext.githubpages",
]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]
html_theme = "sphinx_rtd_theme"
html_theme_options = {"navigation_depth": 4, "titles_only": False}
