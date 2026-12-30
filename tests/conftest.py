import os
import tempfile

# Must run before any judge module is imported: tests write to a throwaway data dir, never data/.
if "KF_DATA_DIR" not in os.environ:
    os.environ["KF_DATA_DIR"] = tempfile.mkdtemp(prefix="kf_judge_test_")

import pytest  # noqa: E402

from kernel_judge import gpu  # noqa: E402

# Without a GPU the CPU-only tests run on the settings of a card we have a complete profile for.
if gpu.detect() is None:
    os.environ.setdefault("KF_GPU_PROFILE", "mx450")


@pytest.fixture
def mx450():
    """For tests built on MX450 measurements: judge as if on that card, whatever GPU this machine has."""
    with gpu.using(gpu.combine(None, gpu.profile_path("mx450"))) as g:
        yield g
