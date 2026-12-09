"""StackView: a minimal viewer for HAL-4000 .dax and .zarr microscope image stacks."""
import os

# numpy in the stackview env uses MKL with the INTEL threading layer, which kills the
# process (0xc06d007f) on non-trivial BLAS calls. Must be set before numpy is imported.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

__version__ = "1.0"
