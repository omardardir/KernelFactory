import os
import tempfile

# Must run before any judge module is imported: tests write to a throwaway data dir, never data/.
if "KF_DATA_DIR" not in os.environ:
    os.environ["KF_DATA_DIR"] = tempfile.mkdtemp(prefix="kf_judge_test_")
