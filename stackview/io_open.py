"""Pick the right reader for a path: X.dax, X.inf, a .zarr store or anything inside one, a
TIFF stack, or a MERlin output folder (its mosaic, with its decoded transcripts: merfish)."""
import os

from .io_dax import DaxMovie
from .io_tiff import TiffMovie, is_tiff
from .io_zarr import ZarrMovie, array_path_of, find_store_root


class OpenError(ValueError):
    pass


def open_movie(path, array_path=None, choose=None):
    p = os.path.abspath(path)
    low = p.lower()
    if low.endswith(".inf"):
        base = p[:-4]
        if os.path.isfile(base + ".dax"):
            return DaxMovie(base + ".dax")
        if os.path.isdir(base + ".zarr"):
            return ZarrMovie(base + ".zarr", array_path, choose)
        raise OpenError(f"Neither {os.path.basename(base)}.dax nor {os.path.basename(base)}.zarr exists.")
    if low.endswith(".dax"):
        return DaxMovie(p)
    if is_tiff(p):
        return open_tiff(p)
    root = find_store_root(p)
    if root is None:
        from . import merfish
        if merfish.is_experiment(p):
            return merfish.open_image(merfish.open_dataset(p))
        raise OpenError(f"Not a .dax movie, zarr store, TIFF or MERlin output folder:\n{p}")
    # an array's folder, metadata or chunk file opens that array (if it is a movie)
    return ZarrMovie(root, array_path, choose, prefer=array_path_of(root, p))


def open_tiff(path):
    r"""A TIFF stack. The mosaic of a MERlin output (...\GenerateMosaic\images\mosaic.tif)
    opens as the experiment does (its transcripts over it); any other TIFF by itself, with
    the channels and z its own tags tell (an ImageJ hyperstack)."""
    from . import merfish
    from .layout import Layout
    low = os.path.normcase(path)
    up2 = os.path.dirname(os.path.dirname(low))
    if os.path.basename(low) == "mosaic.tif" and os.path.basename(up2) == "generatemosaic":
        root = os.path.dirname(os.path.dirname(os.path.dirname(path)))
        if merfish.is_experiment(root):
            try:
                ds = merfish.open_dataset(root)
            except merfish.MerfishError:
                ds = None
            if ds is not None and ds.mosaic_path:
                return merfish.open_image(ds)
    movie = TiffMovie(path)
    dims = movie.layout_dims
    if dims is not None:
        movie.layout = Layout(dims[0], dims[1], dims[2], None, "tiff", order=dims[3])
    return movie
