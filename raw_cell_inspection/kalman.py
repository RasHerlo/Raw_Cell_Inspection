"""ImageJ's Kalman stack filter (Christopher Philip Mauer).

Frame 0 is copied unchanged and seeds the prediction. The error starts at the
acquisition-noise variance V. Each later frame, with measurement M, bias G and
running prediction I_pred, is

    K = E / (E + V)
    I = G * I_pred + (1 - G) * M + K * (M - I_pred)
    E = E * (1 - K)

and that corrected frame becomes the next prediction. Defaults are the
plugin's: V = 0.05, G = 0.8. V is an absolute variance, the same number on
8-bit and 16-bit data, which is how the ImageJ plugin uses it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import tifffile

from raw_cell_inspection.analysis import Cancelled

DEFAULT_ACQUISITION_NOISE = 0.05
DEFAULT_GAIN = 0.8


def kalman_path_for(stack_path: str | os.PathLike) -> Path:
    """``movie.tif`` -> ``movie_kalman.tif`` in the same folder."""
    stack_path = Path(stack_path)
    return stack_path.with_name(stack_path.stem + "_kalman" + stack_path.suffix)


def kalman_stack(
    stack: np.ndarray,
    acquisition_noise: float = DEFAULT_ACQUISITION_NOISE,
    gain: float = DEFAULT_GAIN,
    progress=None,
) -> np.ndarray:
    """Return a filtered copy. The output dtype matches the input."""
    frames = list(_iter_filtered_frames(stack, acquisition_noise, gain, progress))
    return np.stack(frames, axis=0)


def write_kalman_stack(
    stack: np.ndarray,
    path: str | os.PathLike,
    acquisition_noise: float = DEFAULT_ACQUISITION_NOISE,
    gain: float = DEFAULT_GAIN,
    progress=None,
) -> None:
    """Write the filtered movie as one volume. A cancelled run leaves no file behind."""
    path = Path(path)
    tmp = path.with_name(path.name + ".partial")
    out = None
    try:
        out = tifffile.memmap(
            tmp,
            shape=tuple(int(s) for s in stack.shape),
            dtype=_native_dtype(stack.dtype),
            photometric="minisblack",
            bigtiff=int(stack.nbytes) >= 2**32,
        )
        for index, frame in enumerate(_iter_filtered_frames(stack, acquisition_noise, gain, progress)):
            out[index] = frame
        _close_memmap(out)
        out = None
        os.replace(tmp, path)
    except Exception:
        try:
            _close_memmap(out)
        except Exception:
            pass
        tmp.unlink(missing_ok=True)
        raise


def _close_memmap(arr) -> None:
    if arr is None:
        return
    flush = getattr(arr, "flush", None)
    if flush is not None:
        flush()
    mmap = getattr(arr, "_mmap", None)
    if mmap is not None and not getattr(mmap, "closed", False):
        mmap.close()


def _native_dtype(dtype) -> np.dtype:
    return np.dtype(dtype).newbyteorder("=")


def _cast_frame(values: np.ndarray, dtype: np.dtype) -> np.ndarray:
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(values, info.min, info.max).astype(dtype)
    return np.asarray(values, dtype=dtype)


def _iter_filtered_frames(stack: np.ndarray, acquisition_noise: float, gain: float, progress):
    n_frames, height, width = stack.shape
    dtype = _native_dtype(stack.dtype)
    noise = float(acquisition_noise)
    bias = float(gain)
    predicted = None
    predictedvar = None
    for index in range(n_frames):
        raw = np.asarray(stack[index])
        if index == 0:
            frame = np.array(raw, dtype=dtype, copy=True)
            predicted = frame.astype(np.float64)
            predictedvar = np.full((height, width), noise, dtype=np.float64)
        else:
            observed = raw.astype(np.float64, copy=False)
            denom = predictedvar + noise
            kalman = np.zeros_like(predictedvar)
            np.divide(predictedvar, denom, out=kalman, where=denom != 0)
            corrected = bias * predicted + (1.0 - bias) * observed + kalman * (observed - predicted)
            predictedvar = predictedvar * (1.0 - kalman)
            predicted = corrected
            frame = _cast_frame(corrected, dtype)
        if progress is not None and progress((index + 1) / n_frames) is False:
            raise Cancelled()
        yield np.ascontiguousarray(frame)
