"""A small synthetic MERlin output folder, with known transcripts: for tests.

4 FOVs of 64 x 64 pixels (0.5 um a pixel) on a 2 x 2 grid; a FOV's pixel (x, y) lies at
global = position + A @ (x, y) + b, A a flip and transpose (as MERlin's flags can make it),
which the reader must find from the transcripts alone. The mosaic has 2 um pixels, 3 data
channels x 2 z, with one bright pixel at each transcript of gene G1 in the DAPI channel."""
import json
import os

import numpy as np

FOV = 64
MPP = 0.5
MOSAIC_UM = 2.0
A = np.array([[0.0, -MPP], [MPP, 0.0]])          # transpose + flip
B = np.array([FOV * MPP, 0.0])
POSITIONS = np.array([[0.0, 0.0], [32.0, 0.0], [0.0, 32.0], [32.0, 32.0]])
ORIGIN = (-10.0, -6.0)                            # global microns of mosaic pixel (0, 0)
SIZE = (40, 36)                                   # mosaic (width, height)
CHANNELS = ["bit1", "DAPI", "polyT"]
NZ = 2
GENES = ["G1", "G2", "Blank-1", "G3"]            # codebook rows: barcode ids 0..3


def to_global(fov, x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)     # (no matmul: see merfish.det2)
    return (POSITIONS[fov, 0] + A[0, 0] * x + A[0, 1] * y + B[0],
            POSITIONS[fov, 1] + A[1, 0] * x + A[1, 1] * y + B[1])


def to_mosaic(gx, gy):
    return (gx - ORIGIN[0]) / MOSAIC_UM, (gy - ORIGIN[1]) / MOSAIC_UM


def transcripts(n=400, seed=1):
    rng = np.random.default_rng(seed)
    fov = rng.integers(0, len(POSITIONS), n)
    x, y = rng.uniform(2, FOV - 2, n), rng.uniform(2, FOV - 2, n)
    barcode = rng.choice(len(GENES), n, p=[0.4, 0.3, 0.1, 0.2])
    z = rng.integers(0, NZ, n).astype(float)
    gx, gy = to_global(fov, x, y)
    return {"barcode_id": barcode, "global_x": gx, "global_y": gy, "global_z": z, "x": x, "y": y, "fov": fov,
            "cell_index": np.full(n, -1)}


def write(root, layout="merlin", mosaic=True, masks=True, n=400):
    """Write the folder; returns the transcripts written ({column: array}).
    layout "merlin": ExportBarcodes\\barcodes.csv; "cb": ExportBarcodes_CB0 and _CB1 (two
    codebooks, the transcripts split between them)."""
    import tifffile
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "positions.csv"), "w") as f:
        f.writelines(f"{x:.2f}, {y:.2f}\n" for x, y in POSITIONS)
    with open(os.path.join(root, "microscope_parameters.json"), "w") as f:
        json.dump({"flip_horizontal": False, "flip_vertical": True, "transpose": True, "microns_per_pixel": MPP}, f)
    t = transcripts(n)
    cols = list(t)

    def write_csv(folder, rows):
        os.makedirs(os.path.join(root, folder))
        with open(os.path.join(root, folder, "barcodes.csv"), "w") as f:
            f.write(",".join(cols) + "\n")
            for i in rows:
                f.write(",".join(repr(float(t[c][i])) if t[c].dtype.kind == "f" else str(int(t[c][i]))
                                 for c in cols) + "\n")

    def write_codebook(name, genes):
        with open(os.path.join(root, name), "w") as f:
            f.write("name,id,RS1,RS2\n")
            f.writelines(f"{g},nan,1,0\n" for g in genes)
    if layout == "merlin":
        write_codebook("codebook_0_test.csv", GENES)
        write_csv("ExportBarcodes", range(n))
    else:
        write_codebook("codebook_0_a.csv", GENES)
        write_codebook("codebook_1_b.csv", ["H1", "Blank-1", "H2", "H3"])
        write_csv("ExportBarcodes_CB0", range(0, n, 2))
        write_csv("ExportBarcodes_CB1", range(1, n, 2))
    if mosaic:
        gm = os.path.join(root, "GenerateMosaic")
        os.makedirs(os.path.join(gm, "images"))
        os.makedirs(os.path.join(gm, "tasks"))
        with open(os.path.join(gm, "tasks", "task.json"), "w") as f:
            json.dump({"data_channels": CHANNELS, "microns_per_pixel": MOSAIC_UM}, f)
        s = 1 / MOSAIC_UM
        np.savetxt(os.path.join(gm, "micron_to_mosaic_pixel_transform.csv"),
                   np.array([[s, 0, -ORIGIN[0] * s], [0, s, -ORIGIN[1] * s], [0, 0, 1]]))
        w, h = SIZE
        frames = np.full((len(CHANNELS) * NZ, h, w), 100, np.uint16)
        for c in range(len(CHANNELS)):
            frames[c * NZ:(c + 1) * NZ] += 1000 * c + 10 * np.arange(NZ, dtype=np.uint16)[:, None, None]
        px, py = to_mosaic(t["global_x"], t["global_y"])
        g1 = t["barcode_id"] == 0
        frames[1 * NZ + t["global_z"][g1].astype(int), np.floor(py[g1]).astype(int), np.floor(px[g1]).astype(int)] = 5000
        tifffile.imwrite(os.path.join(gm, "images", "mosaic.tif"), frames, imagej=True, metadata={"axes": "CYX"})
    if masks:
        seg = os.path.join(root, "CellPoseSegment", "segmentation_label")
        os.makedirs(seg)
        for f in range(len(POSITIONS)):
            lab = np.zeros((NZ, FOV, FOV), np.int32)
            lab[:, 10:20, 30:50] = f + 1          # one cell: rows (y) 10..19, columns (x) 30..49
            np.save(os.path.join(seg, f"segmentation_label_{f}.npy"), lab)
    return t
