"""`python -m kernel_judge` is the same as `kernel-judge`."""
import sys

from kernel_judge.cli import main

if __name__ == "__main__":
    sys.exit(main())
