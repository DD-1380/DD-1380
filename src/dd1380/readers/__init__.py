"""Swappable model packages.

Import a backend from its own module. This package does not load weights:
checkbox networks from ``dd1380.readers.keras``, interior ink from
``dd1380.readers.luminosity``, diagram ink from ``dd1380.readers.diagram``,
handwriting from ``dd1380.readers.trocr``, and the language-model reader
from ``dd1380.readers.llm``.
"""
