import importlib

import pytest


@pytest.mark.parametrize("package", ["data", "eval", "policy", "skills", "wipe"])
def test_packages_import(package):
    assert importlib.import_module(package) is not None
