"""Pick the right reader for a path: X.dax, X.inf, a .zarr store or anything inside one."""
import os

from .io_dax import DaxMovie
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
    root = find_store_root(p)
    if root is None:
        raise OpenError(f"Not a .dax movie or zarr store:\n{p}")
    # an array's folder, metadata or chunk file opens that array (if it is a movie)
    return ZarrMovie(root, array_path, choose, prefer=array_path_of(root, p))
