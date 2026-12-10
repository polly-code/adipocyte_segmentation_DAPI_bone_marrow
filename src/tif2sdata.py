#!/usr/bin/env python
"""
Add adipocyte instance segmentation to an existing SpatialData zarr
(e.g. proseg output) as a side-by-side label layer + AnnData table
(+ optional polygons shape).

The existing elements (proseg labels, tables, points, shapes) are not modified.

Outputs added to the zarr:
- labels/<label_name>   : Labels2DModel (uint16/32 instance map)
- tables/<table_name>   : AnnData, one row per adipocyte with morphology features
- shapes/<shapes_name>  : ShapesModel polygons (optional, --polygons)
"""

from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
import tifffile
import typer
from anndata import AnnData
from shapely.geometry import Polygon
from skimage.measure import find_contours, regionprops_table

import spatialdata as sd
from spatialdata.models import Labels2DModel, ShapesModel, TableModel
from spatialdata.transformations import Identity, Scale
from spatialdata._io.format import (
    PointsFormatV01,
    RasterFormatV02,
    ShapesFormatV02,
    SpatialDataContainerFormatV01,
    TablesFormatV01,
)

app = typer.Typer()


# -----------------------------------------------------------------------------
# Table
# -----------------------------------------------------------------------------
def build_adipocyte_table(
    instances: np.ndarray,
    intensity_image: Optional[np.ndarray],
    region_key: str,
    instance_key: str,
    pixel_size_um: Optional[float],
) -> AnnData:
    """One row per adipocyte. Features in obs."""
    props = (
        "label", "area", "centroid", "bbox",
        "eccentricity", "solidity", "perimeter",
        "equivalent_diameter_area", "major_axis_length", "minor_axis_length",
    )
    if intensity_image is not None:
        props = props + ("intensity_mean", "intensity_max", "intensity_min")
        tbl = regionprops_table(instances, intensity_image=intensity_image, properties=props)
    else:
        tbl = regionprops_table(instances, properties=props)

    df = pd.DataFrame(tbl).rename(
        columns={
            "label": instance_key,
            "centroid-0": "centroid_y",
            "centroid-1": "centroid_x",
            "bbox-0": "bbox_min_y",
            "bbox-1": "bbox_min_x",
            "bbox-2": "bbox_max_y",
            "bbox-3": "bbox_max_x",
        }
    )

    if pixel_size_um is not None:
        df["area_um2"] = df["area"] * (pixel_size_um ** 2)
        df["equivalent_diameter_um"] = df["equivalent_diameter_area"] * pixel_size_um
        df["major_axis_um"] = df["major_axis_length"] * pixel_size_um
        df["minor_axis_um"] = df["minor_axis_length"] * pixel_size_um
        df["perimeter_um"] = df["perimeter"] * pixel_size_um

    df.index = df[instance_key].astype(str)
    df.index.name = None

    adata = AnnData(
        X=np.zeros((len(df), 0), dtype=np.float32),  # no gene expression
        obs=df,
    )
    adata.obs["region"] = pd.Categorical([region_key] * len(df), categories=[region_key])
    return adata


# -----------------------------------------------------------------------------
# Polygons (optional)
# -----------------------------------------------------------------------------
def labels_to_polygons(instances: np.ndarray, instance_key: str) -> gpd.GeoDataFrame:
    """Marching-squares contour per instance. Skips instances with < 4 boundary points."""
    geoms, ids = [], []
    for lbl in np.unique(instances):
        if lbl == 0:
            continue
        binary = instances == lbl
        contours = find_contours(binary.astype(np.uint8), level=0.5)
        if not contours:
            continue
        # Largest contour (handles instances with holes — outer boundary only)
        contour = max(contours, key=len)
        if len(contour) < 4:
            continue
        # contour is (row, col) = (y, x); shapely expects (x, y)
        poly = Polygon(contour[:, ::-1])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            continue
        geoms.append(poly)
        ids.append(int(lbl))

    gdf = gpd.GeoDataFrame({instance_key: ids, "geometry": geoms}, geometry="geometry")
    return gdf


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def add_adipocytes_to_sdata(
    sdata_path: str,
    instances_tif: str,
    label_name: str,
    table_name: str,
    shapes_name: Optional[str],
    intensity_tif: Optional[str],
    scale: float,
    coordinate_system: str,
    pixel_size_um: Optional[float],
    overwrite: bool,
) -> None:
    sdata = sd.read_zarr(sdata_path)

    # Collision checks (refuse silent overwrites unless --overwrite)
    existing = {
        "labels": list(sdata.labels.keys()),
        "tables": list(sdata.tables.keys()),
        "shapes": list(sdata.shapes.keys()),
    }
    typer.echo(f"Existing elements: {existing}")
    for kind, key, name in [
        ("labels", label_name, "--label-name"),
        ("tables", table_name, "--table-name"),
    ] + ([("shapes", shapes_name, "--shapes-name")] if shapes_name else []):
        if name in existing[kind] and not overwrite:
            raise ValueError(
                f"'{kind}/{key}' already exists. Use --overwrite or a different "
                f"{name}."
            )

    # Load + validate instance mask
    instances = tifffile.imread(instances_tif)
    if instances.ndim != 2:
        raise ValueError(f"Expected 2D label image, got shape {instances.shape}")
    if instances.dtype not in (np.uint16, np.uint32, np.int32, np.int64):
        typer.echo(f"Casting instances {instances.dtype} -> uint32")
        instances = instances.astype(np.uint32)

    n_instances = int(instances.max())
    typer.echo(f"Loaded {n_instances} instances from {instances_tif} "
               f"(shape={instances.shape}, dtype={instances.dtype})")

    # Optional DAPI for intensity features
    intensity = tifffile.imread(intensity_tif) if intensity_tif else None
    if intensity is not None and intensity.shape != instances.shape:
        raise ValueError(
            f"Intensity image shape {intensity.shape} != instance shape {instances.shape}"
        )

    # Coordinate transform
    if scale == 1.0:
        transform = Identity()
    else:
        transform = Scale([scale, scale], axes=("y", "x"))

    # Labels layer
    instance_key = (
        f"{label_name[:-1]}_id" if label_name.endswith("s") else f"{label_name}_id"
    )
    labels = Labels2DModel.parse(
        instances,
        dims=("y", "x"),
        transformations={coordinate_system: transform},
    )
    sdata[label_name] = labels

    # Table
    adata = build_adipocyte_table(
        instances,
        intensity_image=intensity,
        region_key=label_name,
        instance_key=instance_key,
        pixel_size_um=pixel_size_um,
    )
    table = TableModel.parse(
        adata,
        region=label_name,
        region_key="region",
        instance_key=instance_key,
    )
    sdata[table_name] = table

    # Optional polygons
    if shapes_name:
        typer.echo("Extracting polygons (may take a moment for large slides)...")
        gdf = labels_to_polygons(instances, instance_key=instance_key)
        shapes = ShapesModel.parse(
            gdf, transformations={coordinate_system: transform}
        )
        sdata[shapes_name] = shapes

    # Persist (write in OME-Zarr 0.4 / zarr v2 format to match older proseg zarrs)
    v2_formats = [
        RasterFormatV02(),
        ShapesFormatV02(),
        PointsFormatV01(),
        TablesFormatV01(),
        SpatialDataContainerFormatV01(),
    ]
    sdata.write_element(label_name, overwrite=overwrite, sdata_formats=v2_formats)
    sdata.write_element(table_name, overwrite=overwrite, sdata_formats=v2_formats)
    if shapes_name:
        sdata.write_element(shapes_name, overwrite=overwrite, sdata_formats=v2_formats)

    typer.echo(
        f"Added to {sdata_path}:\n"
        f"  labels/{label_name}  ({n_instances} instances)\n"
        f"  tables/{table_name}  ({len(adata)} rows, {adata.obs.shape[1]} features)"
        + (f"\n  shapes/{shapes_name}  ({len(gdf)} polygons)" if shapes_name else "")
    )


@app.command()
def main(
    sdata_zarr: str = typer.Option(..., help="Existing SpatialData zarr path"),
    instances_tif: str = typer.Option(..., help="Adipocyte instance label .tif"),
    label_name: str = typer.Option("adipocytes", help="Name for the new labels layer"),
    table_name: str = typer.Option("adipocyte_table", help="Name for the new table"),
    polygons: bool = typer.Option(
        False, "--polygons/--no-polygons",
        help="Also extract polygons and add as a shapes layer.",
    ),
    shapes_name: str = typer.Option(
        "adipocyte_polygons", help="Name for the shapes layer (if --polygons)."
    ),
    intensity_tif: Optional[str] = typer.Option(
        None, help="Optional DAPI .tif for mean/min/max intensity features."
    ),
    scale: float = typer.Option(
        1.0,
        help="Scale factor mask px -> SpatialData coords. 1.0 if same pixel grid.",
    ),
    coordinate_system: str = typer.Option(
        "global", help="Coordinate system to attach the transformation to."
    ),
    pixel_size_um: Optional[float] = typer.Option(
        None, help="Pixel size in microns; adds *_um feature columns."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite if elements already exist."
    ),
):
    add_adipocytes_to_sdata(
        sdata_path=sdata_zarr,
        instances_tif=instances_tif,
        label_name=label_name,
        table_name=table_name,
        shapes_name=shapes_name if polygons else None,
        intensity_tif=intensity_tif,
        scale=scale,
        coordinate_system=coordinate_system,
        pixel_size_um=pixel_size_um,
        overwrite=overwrite,
    )


if __name__ == "__main__":
    app()