#!/usr/bin/env python
"""
WSI inference wrapper for ONNX adipocyte model.

Pipeline
--------
1. Load WSI (tifffile); stretch intensities per slide (p1 -> 0, p99.5 -> 255)
2. Sliding window ONNX inference, --batch-size tiles per run
   (on a GPU/ORT failure the batch is halved and retried, down to 1).
   Batch preparation and tile accumulation run in background threads so the
   GPU is not idle while the CPU works.
3. Accumulate:
      - semantic probabilities
      - distance-to-boundary predictions
4. Average overlapping tiles
5. Postprocessing:
      - threshold semantic map
      - smooth distance map (row chunks in parallel threads)
      - detect local maxima (cell centers)
      - marker-controlled watershed (per connected component, parallel threads)
      - convex hull per instance
      - drop instances outside the tissue mask
6. Save instance segmentation
"""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
import onnxruntime as ort
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, RuntimeException
import tifffile
import typer

from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed
from skimage.morphology import (
    remove_small_objects,
    closing,
    convex_hull_image,
    disk,
)
from skimage.filters import threshold_otsu

app = typer.Typer(help="WSI inference with ONNX adipocyte model")


def to_uint8(img2d: np.ndarray) -> np.ndarray:
    if img2d.dtype == np.uint8:
        return img2d
    if img2d.dtype == np.uint16:
        return (img2d >> 8).astype(np.uint8)

    a = img2d.astype(np.float32)
    mn, mx = float(a.min()), float(a.max())
    if mx <= mn:
        return np.zeros(a.shape, dtype=np.uint8)

    a = (a - mn) * (255.0 / (mx - mn))
    return a.clip(0, 255).astype(np.uint8)


def load_wsi(path: str) -> np.ndarray:
    img = tifffile.imread(path)

    if img.ndim == 2:
        return img

    if img.ndim == 3:
        return img

    raise ValueError(f"Unsupported WSI shape {img.shape}")


def stretch_to_uint8(img2d: np.ndarray, lo: float, hi: float, rows: int = 2048) -> np.ndarray:
    """Linear map lo -> 0, hi -> 255, clipped, uint8. Row chunks keep the float copy small."""
    out = np.empty(img2d.shape, dtype=np.uint8)
    if hi <= lo:
        out[:] = 0
        return out
    scale = 255.0 / (hi - lo)
    for r in range(0, img2d.shape[0], rows):
        a = (img2d[r:r + rows].astype(np.float32) - lo) * scale
        out[r:r + rows] = np.clip(a, 0, 255).astype(np.uint8)
    return out


def preprocess_patch(patch: np.ndarray) -> np.ndarray:
    patch = patch.astype(np.float32)
    patch = patch / 255.0
    patch = (patch - 0.5) / 0.2
    patch = patch[None, None, :, :]
    return patch


def tissue_mask_from_dapi(
    dapi: np.ndarray,
    downsample: int = 8,
    blur_sigma: float = 2.0,
    close_radius: int = 3,
) -> np.ndarray:
    """
    Otsu tissue mask from the DAPI plane.

    Pipeline: Gaussian blur -> Otsu threshold -> binary mask ->
    morphological close (small disk) -> fill holes.

    Fill-holes (size-independent) closes DAPI-dark adipocyte interiors
    without needing a large closing element. Note: adipocytes open to true
    background at the tissue edge are not enclosed, so they will not fill.

    Computed on a downsampled copy for speed, then upsampled to full res.
    """
    d = to_uint8(dapi).astype(np.float32)
    small = d[::downsample, ::downsample]

    small = ndi.gaussian_filter(small, sigma=blur_sigma)

    try:
        t = threshold_otsu(small)
    except ValueError:
        # flat image -> no tissue
        return np.zeros(dapi.shape, dtype=bool)

    m_small = small > t
    if close_radius > 0:
        m_small = closing(m_small, disk(close_radius))
    m_small = ndi.binary_fill_holes(m_small)

    # nearest-neighbour upsample back to full frame
    m = np.repeat(np.repeat(m_small, downsample, axis=0), downsample, axis=1)
    m = m[: dapi.shape[0], : dapi.shape[1]]
    return m


def cleanup_labels(
    labels: np.ndarray,
    make_convex: bool = True,
    tissue: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Per-instance postprocessing on bounding-box crops (via find_objects):
      - replace each instance with its convex hull (adipocytes are ~round)
      - drop instances whose centroid falls outside the tissue mask

    Convex hulls can extend past the original object, so writes only fill
    background pixels within the crop and never overwrite an existing label.
    """
    slices = ndi.find_objects(labels)
    out = np.zeros_like(labels)

    for i, sl in enumerate(slices):
        if sl is None:
            continue

        lab = i + 1
        crop = labels[sl] == lab

        # drop instances outside tissue, judged by centroid
        if tissue is not None:
            ys, xs = np.nonzero(crop)
            cy = int(ys.mean()) + sl[0].start
            cx = int(xs.mean()) + sl[1].start
            if not tissue[cy, cx]:
                continue

        obj = convex_hull_image(crop) if make_convex else crop

        out_crop = out[sl]
        write = obj & (out_crop == 0)
        out_crop[write] = lab

    return out


def n_workers() -> int:
    """CPU cores available to this process (respects SLURM/cgroup CPU limits)."""
    return len(os.sched_getaffinity(0))


def gaussian_filter_parallel(img: np.ndarray, sigma: float, workers: int) -> np.ndarray:
    """
    ndi.gaussian_filter on row chunks in parallel threads. Identical result:
    each chunk gets a halo of the kernel radius, and chunk edges that are
    image edges use the same boundary mode as the full-frame filter.
    """
    H = img.shape[0]
    radius = int(4.0 * sigma + 0.5)  # scipy default truncate=4.0
    step = -(-H // workers)
    out = np.empty_like(img)

    def run(a):
        b = min(a + step, H)
        lo, hi = max(0, a - radius), min(H, b + radius)
        out[a:b] = ndi.gaussian_filter(img[lo:hi], sigma=sigma)[a - lo:b - lo]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, range(0, H, step)))
    return out


def watershed_parallel(energy: np.ndarray, markers: np.ndarray, mask: np.ndarray, workers: int) -> np.ndarray:
    """
    watershed(energy, markers, mask=mask) run separately on each connected
    component of mask (same connectivity as watershed), on bounding-box crops,
    in parallel threads. Flooding cannot cross between components, so the
    result is the same as one full-frame call.
    """
    comp, _ = ndi.label(mask)
    out = np.zeros(mask.shape, dtype=markers.dtype)

    def run(item):
        i, sl = item
        m = comp[sl] == i
        mk = np.where(m, markers[sl], 0)
        if not mk.any():
            return
        lab = watershed(energy[sl], mk, mask=m)
        out[sl][m] = lab[m]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(run, enumerate(ndi.find_objects(comp), start=1)))
    return out


def infer_wsi_onnx(
    input_wsi: str,
    output_mask: str,
    model_onnx: str,
    tile_size: int = 512,
    stride: int = 256,
    channels: Optional[List[int]] = None,
    threshold: float = 0.5,
    sigma: float = 1.0,
    min_distance: int = 10,
    max_size: int = 200,
    make_convex: bool = True,
    use_tissue_mask: bool = True,
    save_tissue: bool = False,
    tissue_downsample: int = 8,
    tissue_blur_sigma: float = 2.0,
    tissue_close_radius: int = 3,
    batch_size: int = 1,
    normalize: bool = True,
    norm_lo_pct: float = 1.0,
    norm_hi_pct: float = 99.5,
):

    img = load_wsi(input_wsi)

    if img.ndim == 3:
        C, H, W = img.shape
        if channels is None or len(channels) == 0:
            channels = [0]

        for c in channels:
            if c < 0 or c >= C:
                raise ValueError(f"Channel {c} outside image range")

    else:
        H, W = img.shape
        channels = None

    typer.echo(
        f"WSI shape: {img.shape}, tile_size={tile_size}, stride={stride}, "
        f"channels={channels if channels is not None else 'grayscale'}, batch_size={batch_size}"
    )

    prob_map = np.zeros((H, W), dtype=np.float32)
    dist_map = np.zeros((H, W), dtype=np.float32)

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(model_onnx, providers=providers)

    print("Available providers:", ort.get_available_providers())
    print("Session providers:", sess.get_providers())

    if normalize:
        # slide-level stretch of the image the model sees (percentiles from every 4th pixel)
        src = img[channels].max(axis=0) if img.ndim == 3 else img
        lo, hi = (float(v) for v in np.percentile(src[::4, ::4], [norm_lo_pct, norm_hi_pct]))
        typer.echo(f"Normalizing: p{norm_lo_pct}={lo:.1f} -> 0, p{norm_hi_pct}={hi:.1f} -> 255")
        inf_img = stretch_to_uint8(src, lo, hi)
        del src

        def tile(y, x):
            return inf_img[y:y + tile_size, x:x + tile_size]
    else:
        def tile(y, x):
            if img.ndim == 3:
                return img[channels, y:y + tile_size, x:x + tile_size].max(axis=0)
            return img[y:y + tile_size, x:x + tile_size]

    ys = range(0, H - tile_size + 1, stride)
    xs = range(0, W - tile_size + 1, stride)
    coords = [(y, x) for y in ys for x in xs]

    # tiles per pixel = (tiles covering its row) * (tiles covering its column)
    cy = np.zeros(H, dtype=np.float32)
    cx = np.zeros(W, dtype=np.float32)
    for y in ys:
        cy[y:y + tile_size] += 1
    for x in xs:
        cx[x:x + tile_size] += 1
    count_map = np.outer(cy, cx)

    def prepare(start, n):
        chunk = coords[start:start + n]
        return chunk, np.concatenate([preprocess_patch(to_uint8(tile(y, x))) for y, x in chunk])

    def accumulate(chunk, sem_logits, dist_pred):
        probs = 1.0 / (1.0 + np.exp(-np.clip(sem_logits[:, 0], -80, 80)))
        for k, (y, x) in enumerate(chunk):
            prob_map[y:y + tile_size, x:x + tile_size] += probs[k]
            dist_map[y:y + tile_size, x:x + tile_size] += dist_pred[k, 0]

    # prep (thread 1) and accumulation (thread 2) overlap with sess.run on the GPU;
    # one worker each keeps batch order, so sums are identical to a serial loop
    with ThreadPoolExecutor(1) as prep, ThreadPoolExecutor(1) as acc:
        i = 0
        nxt = prep.submit(prepare, 0, batch_size)
        pending = None
        while i < len(coords):
            chunk, batch = nxt.result()
            nxt = prep.submit(prepare, i + len(chunk), batch_size) if i + len(chunk) < len(coords) else None

            try:
                sem_logits, dist_pred = sess.run(None, {"input": batch})
            except (Fail, RuntimeException) as e:
                if len(chunk) == 1:
                    raise
                batch_size = max(1, len(chunk) // 2)
                typer.echo(f"Run failed at batch {len(chunk)}, retrying with {batch_size}: {e}")
                if nxt is not None:
                    nxt.result()  # discard prefetch made with the old batch size
                nxt = prep.submit(prepare, i, batch_size)
                continue

            if pending is not None:
                pending.result()  # at most one batch waiting -> bounded memory
            pending = acc.submit(accumulate, chunk, sem_logits, dist_pred)
            i += len(chunk)

        if pending is not None:
            pending.result()

    typer.echo(f"Processed {len(coords)} tiles (final batch_size={batch_size})")

    count_map[count_map == 0] = 1
    prob_map /= count_map
    dist_map /= count_map

    typer.echo("Running postprocessing...")

    mask = prob_map >= threshold

    workers = n_workers()
    typer.echo(f"Postprocessing with {workers} threads")
    dist_smooth = gaussian_filter_parallel(dist_map, sigma, workers)

    coords = peak_local_max(
        dist_smooth,
        labels=mask,
        footprint=np.ones((3, 3)),
        min_distance=min_distance,
    )

    markers = np.zeros((H, W), dtype=np.int32)

    if len(coords) > 0:
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)

    labels = watershed_parallel(-dist_smooth, markers, mask, workers)

    labels = remove_small_objects(labels, max_size=max_size)

    out_path = Path(output_mask)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tissue = None
    if use_tissue_mask:
        typer.echo("Computing tissue mask (Otsu on DAPI)...")
        dapi = img[channels[0]] if img.ndim == 3 else img
        tissue = tissue_mask_from_dapi(
            dapi,
            downsample=tissue_downsample,
            blur_sigma=tissue_blur_sigma,
            close_radius=tissue_close_radius,
        )

        if save_tissue:
            tissue_path = out_path.parent / f"tissue_{out_path.name}"
            tifffile.imwrite(
                str(tissue_path),
                tissue.astype(np.uint8),
                compression="zstd",
            )
            typer.echo(f"Saved tissue mask to {tissue_path}")

    labels = cleanup_labels(labels, make_convex=make_convex, tissue=tissue)

    tifffile.imwrite(
        str(out_path),
        labels.astype(np.uint32),
        compression="zstd",
        compressionargs={"level": 10},
    )

    typer.echo(f"Saved instance mask to {out_path}")


@app.command()
def run(
    input_wsi: str = typer.Option(..., help="Input WSI path"),
    output_mask: str = typer.Option(..., help="Output instance mask"),
    model_onnx: str = typer.Option(..., help="ONNX model path"),
    tile_size: int = typer.Option(512),
    stride: int = typer.Option(256),
    channels: Optional[List[int]] = typer.Option(
        None,
        "--channels",
        help="Channel indices for multi-channel WSI",
    ),
    threshold: float = typer.Option(0.5),
    sigma: float = typer.Option(1.0),
    min_distance: int = typer.Option(10),
    max_size: int = typer.Option(6000),
    make_convex: bool = typer.Option(
        True,
        help="Replace each instance with its convex hull.",
    ),
    use_tissue_mask: bool = typer.Option(
        True,
        help="Drop instances whose centroid is outside the DAPI tissue mask.",
    ),
    save_tissue: bool = typer.Option(
        False,
        help="Also write the tissue mask as a sidecar TIFF.",
    ),
    tissue_downsample: int = typer.Option(
        8,
        help="Downsample factor for tissue mask (speed).",
    ),
    tissue_blur_sigma: float = typer.Option(
        2.0,
        help="Gaussian blur sigma before Otsu (on downsampled image).",
    ),
    tissue_close_radius: int = typer.Option(
        3,
        help="Disk radius for morphological closing of the tissue mask. 0 disables.",
    ),
    batch_size: int = typer.Option(
        1,
        help="Tiles per ONNX run. Halved automatically if the run fails (e.g. GPU out of memory).",
    ),
    normalize: bool = typer.Option(
        True,
        help="Stretch slide intensities (norm-lo-pct -> 0, norm-hi-pct -> 255) before inference. "
             "--no-normalize: per-tile 8-bit conversion (uint16 keeps its upper 8 bits).",
    ),
    norm_lo_pct: float = typer.Option(1.0, help="Lower percentile mapped to 0."),
    norm_hi_pct: float = typer.Option(99.5, help="Upper percentile mapped to 255."),
):

    infer_wsi_onnx(
        input_wsi=input_wsi,
        output_mask=output_mask,
        model_onnx=model_onnx,
        tile_size=tile_size,
        stride=stride,
        channels=channels,
        threshold=threshold,
        sigma=sigma,
        min_distance=min_distance,
        max_size=max_size,
        make_convex=make_convex,
        use_tissue_mask=use_tissue_mask,
        save_tissue=save_tissue,
        tissue_downsample=tissue_downsample,
        tissue_blur_sigma=tissue_blur_sigma,
        tissue_close_radius=tissue_close_radius,
        batch_size=batch_size,
        normalize=normalize,
        norm_lo_pct=norm_lo_pct,
        norm_hi_pct=norm_hi_pct,
    )


if __name__ == "__main__":
    app()