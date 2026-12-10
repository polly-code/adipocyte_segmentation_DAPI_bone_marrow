#!/usr/bin/env python
"""
Adipocyte inference on a SpatialData zarr, merged with proseg cells, written back into the same zarr.

1. Extract DAPI (images/<image-name>, channel <dapi-channel>, full resolution) to a temp TIFF.
2. Run run_onnx.py on it -> adipocyte instance labels.
3. Merge with proseg polygons (shapes/<cells>): polygons are rasterized onto the adipocyte pixel
   grid, then adipocyte pixels overwrite them (overlapping cells are clipped, fully covered ones
   disappear). Merged IDs: proseg cell i (row order) -> i + 1; adipocyte k -> k + number of proseg cells.
4. Assign each transcript (points/<transcripts>) to the merged label at its position.
5. Write to the zarr:
     labels/<label-name>        adipocyte instance labels (same transformations as the image)
     tables/<table-name>        one row per adipocyte, morphology + DAPI intensity
     labels/<merged-labels>     merged instance labels
     tables/<merged-table>      cells x genes counts; obs: cell_id, source, source_id, area_px

Unknown options are forwarded unchanged to run_onnx.py, e.g.:
    python run_pipeline.py --sdata-zarr X.zarr --sigma 10 --min-distance 100 --tissue-close-radius 50
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import tifffile
import typer
from anndata import AnnData
from scipy import sparse
from skimage.draw import polygon as draw_polygon
from skimage.measure import regionprops_table
from xarray import DataArray

import spatialdata as sd
from spatialdata.models import Labels2DModel, TableModel
from spatialdata.transformations import get_transformation, get_transformation_between_coordinate_systems

app = typer.Typer()

PROPS = (
    "label", "area", "centroid", "bbox",
    "eccentricity", "solidity", "perimeter",
    "equivalent_diameter_area", "major_axis_length", "minor_axis_length",
    "intensity_mean", "intensity_max", "intensity_min",
)


def affine_to_pixels(sdata, element, labels) -> np.ndarray:
    """3x3 affine (x, y) from the element's intrinsic space to the labels' pixel space."""
    t = get_transformation_between_coordinate_systems(sdata, element, labels)
    return np.asarray(t.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")))


def adipocyte_table(labels, dapi, label_name) -> AnnData:
    instance_key = "adipocyte_id"
    df = pd.DataFrame(regionprops_table(labels, intensity_image=dapi, properties=PROPS)).rename(
        columns={
            "label": instance_key,
            "centroid-0": "centroid_y", "centroid-1": "centroid_x",
            "bbox-0": "bbox_min_y", "bbox-1": "bbox_min_x",
            "bbox-2": "bbox_max_y", "bbox-3": "bbox_max_x",
        }
    )
    df.index = df[instance_key].astype(str).to_numpy()
    df["region"] = pd.Categorical([label_name] * len(df), categories=[label_name])
    return TableModel.parse(AnnData(obs=df), region=label_name, region_key="region", instance_key=instance_key)


def merge(sdata, adipo, adipo_el, cells, transcripts, feature_key, merged_name):
    H, W = adipo.shape
    merged = np.zeros((H, W), dtype=np.uint32)

    # rasterize proseg polygons
    shapes = sdata.shapes[cells]
    m = affine_to_pixels(sdata, shapes, adipo_el)
    n_cells = len(shapes)
    typer.echo(f"Rasterizing {n_cells} polygons from shapes/{cells} onto {H}x{W}...")
    for i, geom in enumerate(shapes.geometry, start=1):
        for poly in getattr(geom, "geoms", [geom]):
            xy = np.asarray(poly.exterior.coords)[:, :2] @ m[:2, :2].T + m[:2, 2] - 0.5  # pixel centres
            rr, cc = draw_polygon(xy[:, 1], xy[:, 0], shape=(H, W))
            merged[rr, cc] = i

    # adipocytes overwrite (priority)
    fg = adipo > 0
    merged[fg] = adipo[fg].astype(np.uint32) + n_cells
    del fg

    area = np.bincount(merged.ravel())
    ids = np.flatnonzero(area[1:]) + 1  # labels present, background excluded
    is_adipo = ids > n_cells

    # assign transcripts by position
    pts = sdata.points[transcripts]
    df = pts[["x", "y", feature_key]].compute()
    mp = affine_to_pixels(sdata, pts, adipo_el)
    x, y = df["x"].to_numpy(), df["y"].to_numpy()
    c = np.floor(mp[0, 0] * x + mp[0, 1] * y + mp[0, 2]).astype(np.int64)
    r = np.floor(mp[1, 0] * x + mp[1, 1] * y + mp[1, 2]).astype(np.int64)
    inb = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    cell = np.zeros(len(df), dtype=np.int64)
    cell[inb] = merged[r[inb], c[inb]]

    genes = df[feature_key].astype("category")
    codes = genes.cat.codes.to_numpy()  # -1 = missing gene name
    keep = (cell > 0) & (codes >= 0)
    rows = np.searchsorted(ids, cell[keep])
    X = sparse.coo_matrix(
        (np.ones(keep.sum(), dtype=np.float32), (rows, codes[keep])),
        shape=(len(ids), len(genes.cat.categories)),
    ).tocsr()

    source_id = np.where(is_adipo, (ids - n_cells).astype(str), "")
    source_id[~is_adipo] = shapes.index.to_numpy()[ids[~is_adipo] - 1].astype(str)
    obs = pd.DataFrame(
        {
            "cell_id": ids,
            "source": pd.Categorical(np.where(is_adipo, "adipocyte", "proseg"), categories=["proseg", "adipocyte"]),
            "source_id": source_id,
            "area_px": area[ids],
            "region": pd.Categorical([merged_name] * len(ids), categories=[merged_name]),
        },
        index=ids.astype(str),
    )
    var = pd.DataFrame(index=genes.cat.categories.astype(str))
    table = TableModel.parse(
        AnnData(X=X, obs=obs, var=var), region=merged_name, region_key="region", instance_key="cell_id"
    )

    typer.echo(
        f"proseg cells: {n_cells} in, {int((~is_adipo).sum())} kept (others fully covered)\n"
        f"adipocytes:   {int(is_adipo.sum())}\n"
        f"transcripts:  {int(keep.sum())}/{len(df)} assigned to a cell, "
        f"{int((codes < 0).sum())} skipped (no {feature_key})"
    )
    return merged, table


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def main(
    ctx: typer.Context,
    sdata_zarr: str = typer.Option(..., help="SpatialData zarr; new labels + tables are added to it."),
    model_onnx: str = typer.Option("/app/models/model.onnx"),
    run_onnx: str = typer.Option("/app/run_onnx.py"),
    image_name: str = typer.Option("morphology_focus"),
    dapi_channel: int = typer.Option(0),
    cells: str = typer.Option("cell_boundaries_proseg", help="Proseg polygons element."),
    transcripts: str = typer.Option("transcripts", help="Points element."),
    feature_key: Optional[str] = typer.Option(None, help="Gene column in the points. Default: from the points metadata."),
    label_name: str = typer.Option("adipocytes"),
    table_name: str = typer.Option("adipocyte_table"),
    merged_labels: str = typer.Option("cell_labels_merged"),
    merged_table: str = typer.Option("table_merged"),
    tmp_dir: Optional[str] = typer.Option(None, help="Where to put the temp DAPI/label TIFFs."),
    overwrite: bool = typer.Option(False, "--overwrite"),
):
    sdata = sd.read_zarr(sdata_zarr)
    on_disk = set(sdata.elements_paths_on_disk())
    targets = {label_name: "labels", table_name: "tables", merged_labels: "labels", merged_table: "tables"}
    existing = [n for n, t in targets.items() if f"{t}/{n}" in on_disk]
    if existing and not overwrite:
        raise FileExistsError(f"{existing} already in {sdata_zarr}. Pass --overwrite to replace.")

    # validate inputs of the merge step before the (long) inference
    pts = sdata.points[transcripts]
    if feature_key is None:
        feature_key = pts.attrs.get("spatialdata_attrs", {}).get("feature_key")
    if feature_key is None or feature_key not in pts.columns:
        raise ValueError(
            f"Gene column {feature_key!r} not found for points/{transcripts}. "
            f"Pass --feature-key, one of: {list(pts.columns)}"
        )
    bad = set(sdata.shapes[cells].geometry.geom_type) - {"Polygon", "MultiPolygon"}
    if bad:
        raise ValueError(f"shapes/{cells} has unsupported geometry types: {bad}")

    image = sdata.images[image_name]
    arr = image if isinstance(image, DataArray) else sd.get_pyramid_levels(image, n=0)
    typer.echo(f"images/{image_name}: dims={arr.dims} shape={arr.shape} channels={list(arr.coords['c'].values)}")
    dapi = np.asarray(arr.data[dapi_channel].compute())

    with tempfile.TemporaryDirectory(prefix="adipo_", dir=tmp_dir) as work:
        dapi_tif = str(Path(work) / "dapi.tif")
        labels_tif = str(Path(work) / "labels.tif")
        tifffile.imwrite(dapi_tif, dapi, compression="deflate")

        cmd = [sys.executable, run_onnx, "--input-wsi", dapi_tif, "--output-mask", labels_tif,
               "--model-onnx", model_onnx, *ctx.args]
        typer.echo(" ".join(cmd))
        subprocess.run(cmd, check=True)

        labels = tifffile.imread(labels_tif)

    if labels.max() == 0:
        raise ValueError("No adipocytes detected; nothing written to the zarr.")

    transformations = get_transformation(image, get_all=True)
    sdata[label_name] = Labels2DModel.parse(labels, dims=("y", "x"), transformations=transformations)
    sdata[table_name] = adipocyte_table(labels, dapi, label_name)
    del dapi

    merged, table = merge(sdata, labels, sdata[label_name], cells, transcripts, feature_key, merged_labels)
    sdata[merged_labels] = Labels2DModel.parse(merged, dims=("y", "x"), transformations=transformations)
    sdata[merged_table] = table

    # remove old versions directly: sdata.delete_element_from_disk() scans all dask-backed
    # elements first, which fails on some spatialdata/dask versions. The in-memory elements
    # were replaced above, so nothing still reads from these folders.
    for n in existing:
        shutil.rmtree(Path(sdata.path) / targets[n] / n)
    sdata.write_element(list(targets))
    typer.echo(f"Wrote {', '.join(f'{t}/{n}' for n, t in targets.items())} to {sdata_zarr}")


if __name__ == "__main__":
    app()