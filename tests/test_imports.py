import subprocess
import sys


def test_logic_modules_do_not_import_qt():
    code = ("import sys; import stackview.io_dax, stackview.io_zarr, stackview.io_open, "
            "stackview.hyperstack, stackview.contrast, stackview.presets, stackview.render, "
            "stackview.document, stackview.layout, stackview.loader, stackview.frame_cache, stackview.browse, "
            "stackview.jobs, stackview.metadata, stackview.listing_cache, stackview.locate, stackview.remote; "
            "print(any(m.startswith('PySide6') for m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_the_remote_control_cli_does_not_import_numpy():
    """stackctl runs for every command: it starts in a fraction of a second."""
    code = "import sys; import stackview.remote; print('numpy' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
