"""Smoke test: proves the package installs and imports correctly."""

import sqlagent


def test_package_imports():
    assert sqlagent.__version__ == "0.1.0"
