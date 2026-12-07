"""Ensures the project root is importable so ``import recon`` works under pytest."""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
