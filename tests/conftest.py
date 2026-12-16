import shutil
import subprocess

import pytest


@pytest.fixture
def isolated():
    if (
        not shutil.which("bwrap")
        or subprocess.run(
            [
                "bwrap",
                "--unshare-all",
                "--ro-bind",
                "/usr",
                "/usr",
                "--symlink",
                "usr/lib",
                "/lib",
                "--symlink",
                "usr/lib64",
                "/lib64",
                "--",
                "/usr/bin/true",
            ],
            check=False,
            capture_output=True,
        ).returncode
    ):
        pytest.skip("Needs Linux with usable bubblewrap")
