# Licensed under a 3-clause BSD style license - see LICENSE.rst
import os

import pytest

from feupy.catalogs.utils import load_catalogs


@pytest.mark.skipif(
    not os.environ.get("GAMMAPY_DATA"),
    reason="Loading the default catalog registry requires Gammapy datasets.",
)
def test_load_catalogs():
    catalogs = load_catalogs()
    assert catalogs is not None
    assert len(catalogs) > 0
