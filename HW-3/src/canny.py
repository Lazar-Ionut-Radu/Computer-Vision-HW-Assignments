import numpy as np
from itertools import product
from typing import Optional
from .filters import gaussian_gradients, generalized_boundaries_gradients

def _multilinear_interpolation(array, p):
    lower = np.floor(p).astype(int)
    weights = p - lower
    
    value = 0.0
    ndim = len(p)
    
    for corner in product((0, 1), repeat=ndim):
        corner = np.array(corner)
        coords = lower + corner
        weight = np.prod(np.where(corner == 1, weights, 1 - weights))
        
        value += weight * array[tuple(coords)]
    
    return value

def _non_maximum_suppression(
    grad_norm: np.ndarray,
    grad_dir: np.ndarray,
    padding_mode: str = "symmetric",
    interpolation_mode: str = "nearest",
) -> np.ndarray:
    grad_norm = np.asarray(grad_norm)
    grad_dir = np.asarray(grad_dir)

    if grad_norm.ndim < 1:
        raise ValueError("Expected at least one spatial dimension.")
    if grad_dir.shape != (*grad_norm.shape, grad_norm.ndim):
        raise ValueError(
            f"'grad_dir' must have shape {(*grad_norm.shape, grad_norm.ndim)}, got {grad_dir.shape}."
        )
    if interpolation_mode not in ("nearest", "linear"):
        raise ValueError(f"Unknown interpolation mode: {interpolation_mode}")

    # (1, 2) padding keeps floor + 1 in bounds at the far edge during linear interpolation
    pad_after = 2 if interpolation_mode == "linear" else 1
    padded_norm = np.pad(
        grad_norm,
        pad_width=[(1, pad_after)] * grad_norm.ndim,
        mode=padding_mode,
    )

    result = np.zeros_like(grad_norm)

    for p in np.ndindex(grad_norm.shape):
        if grad_norm[p] <= 0 or np.all(grad_dir[p] == 0):
            continue

        p_arr = np.asarray(p, dtype=grad_dir.dtype)
        p_plus = p_arr + grad_dir[p]
        p_minus = p_arr - grad_dir[p]

        if interpolation_mode == "nearest":
            idx_plus = tuple(np.round(p_plus).astype(int) + 1)
            idx_minus = tuple(np.round(p_minus).astype(int) + 1)
            value_plus = padded_norm[idx_plus]
            value_minus = padded_norm[idx_minus]
        else:
            value_plus = _multilinear_interpolation(padded_norm, p_plus + 1.0)
            value_minus = _multilinear_interpolation(padded_norm, p_minus + 1.0)

        if grad_norm[p] >= value_plus and grad_norm[p] >= value_minus:
            result[p] = grad_norm[p]

    return result

def _double_threshold(
    magnitude: np.ndarray,
    low: float,
    high: float,
    threshold_mode: str = "percentage"
) -> np.ndarray:
    if low > high:
        raise ValueError("Lower threshold cannot exceed the higher threshold.")
    
    if threshold_mode not in ("percentage", "percentile", "absolute"):
        raise ValueError(f"Unknown threshold mode: {threshold_mode}")
    
    if threshold_mode == "percentage":
        low = low * magnitude.max()
        high = high * magnitude.max()
    elif threshold_mode == "percentile":
        nonzero = magnitude[magnitude > 0]
        
        low = np.percentile(nonzero, low)
        high = np.percentile(nonzero, high)
    elif threshold_mode == "absolute":
        pass # nothing lol

    result = np.zeros(magnitude.shape, dtype=np.uint8)
    result[magnitude >= low] = 1
    result[magnitude >= high] = 2
    
    return result

def _hysteresis(
    thresholded: np.ndarray
) -> np.ndarray:
    ndim = thresholded.ndim
    
    if ndim < 1:
        raise ValueError("Expected at least one spatial dimension.")
    
    result = np.zeros(thresholded.shape, dtype=np.uint8)
   
    # Offsets for finding the neighbours of a point. 
    neighbours = [offset for offset in product((-1, 0, 1), repeat=ndim) if any(delta != 0 for delta in offset)]
    
    # Start from the strong pixels.
    stack = list(zip(*np.nonzero(thresholded == 2)))
    result[thresholded == 2] = 1
    
    # For each strong pixel.
    while stack:
        p = stack.pop()
        
        # Look at it's neighbours. Those that are weak pixels count as edges. Furthermore, a weak
        # pixel that connects to a strong pixel through other weak pixel also counts as an edge.
        for offset in neighbours:
            neighbour = tuple(coordinate + delta for coordinate, delta in zip(p, offset))
            
            # Outside the image disregard.
            if any(coordinate < 0 or coordinate >= size for coordinate, size in zip(neighbour, thresholded.shape)):
                continue
            
            # Add to the stack.
            # Search neighbours of weak pixels for other weak pixels that may count as edges.
            if thresholded[neighbour] == 1 and result[neighbour] == 0:
                result[neighbour] = 1
                stack.append(neighbour)
    
    return result

from itertools import product
from scipy.ndimage import label

def _smooth_hysteresis(
    thresholded: np.ndarray,
    grad_dir: np.ndarray,
    min_size: int = 30,
    max_angle_diff: float = np.deg2rad(22.0),
) -> np.ndarray:
    ndim = thresholded.ndim
    if ndim < 1:
        raise ValueError("Expected at least one spatial dimension.")
    if grad_dir.shape != (*thresholded.shape, ndim):
        raise ValueError(
            f"'grad_dir' must have shape {(*thresholded.shape, ndim)}, got {grad_dir.shape}."
        )

    result = np.zeros(thresholded.shape, dtype=np.uint8)
    visited = np.zeros(thresholded.shape, dtype=bool)

    cos_thresh = np.cos(max_angle_diff)
    sin_tangent_thresh = np.sin(np.deg2rad(40.0))

    # Precompute neighbor offsets and their normalized unit step vectors
    neighbours: list[tuple[tuple[int, ...], np.ndarray]] = []
    for offset in product((-1, 0, 1), repeat=ndim):
        if any(delta != 0 for delta in offset):
            step = np.asarray(offset, dtype=np.float64)
            step /= np.linalg.norm(step)
            neighbours.append((offset, step))

    # Start a separate connected component from each unvisited strong seed (value == 2)
    for seed in zip(*np.nonzero(thresholded == 2)):
        if visited[seed]:
            continue

        visited[seed] = True
        stack = [seed]
        component = [seed]

        while stack:
            p = stack.pop()
            n_p = grad_dir[p]

            for offset, unit_step in neighbours:
                neighbour = tuple(coord + delta for coord, delta in zip(p, offset))

                if any(
                    coord < 0 or coord >= size
                    for coord, size in zip(neighbour, thresholded.shape)
                ):
                    continue

                if thresholded[neighbour] == 0 or visited[neighbour]:
                    continue

                # 1. Local orientation continuity (|.| handles +/- eigenvector sign flips)
                if abs(float(np.dot(n_p, grad_dir[neighbour]))) < cos_thresh:
                    continue

                visited[neighbour] = True
                stack.append(neighbour)
                component.append(neighbour)

        if len(component) >= min_size:
            result[tuple(zip(*component))] = 1

    return result

def _triangle_double(values: np.ndarray, ratio: float = 0.4, n_bins: int = 256) -> tuple[float, float]:
    """Finds (low_t, high_t) using Rosin's unimodal triangle threshold on the histogram tail."""
    hist, bin_edges = np.histogram(values, bins=n_bins)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

    peak_idx = int(np.argmax(hist))
    nonzero_bins = np.flatnonzero(hist > 0)
    end_idx = int(nonzero_bins[-1]) if nonzero_bins.size > 0 else n_bins - 1

    if end_idx <= peak_idx + 1:
        high_t = float(centers[peak_idx])
        return ratio * high_t, high_t

    # Line from (peak_idx, hist[peak_idx]) to (end_idx, 0)
    x1, y1 = float(peak_idx), float(hist[peak_idx])
    x2, y2 = float(end_idx), 0.0
    dx, dy = x2 - x1, y2 - y1
    norm = np.hypot(dx, dy)

    idx = np.arange(peak_idx, end_idx + 1, dtype=np.float64)
    y = hist[peak_idx : end_idx + 1].astype(np.float64)
    distances = np.abs(dy * (idx - x1) - dx * (y - y1)) / norm

    best_idx = peak_idx + int(np.argmax(distances))
    high_t = float(centers[best_idx])
    return ratio * high_t, high_t

def _prune_small_components(binary_edges: np.ndarray, min_total_size: int = 50) -> np.ndarray:
    """Removes 8-connected edge components whose total pixel count is below `min_total_size`."""
    structure = np.ones((3, 3), dtype=np.int32)
    labeled, num_features = label(binary_edges > 0, structure=structure)
    if num_features == 0:
        return np.zeros_like(binary_edges)

    counts = np.bincount(labeled.ravel())
    keep_mask = counts >= min_total_size
    keep_mask[0] = False  # background label 0 is always False
    return keep_mask[labeled].astype(binary_edges.dtype)

def canny_edge_detector(
    image: np.ndarray,
    low_thresh: float,
    high_thresh: float,
    *,
    gradient_kwargs: dict | None = None,
    gradient_method: str = "gaussian",
    threshold_method: str = "percentage",
    padding_mode: str = "symmetric",
    interpolation_mode: str = "nearest"
) -> np.ndarray:
    """Detects edges in a N-D image using the Canny edge detection pipeline.
    
    Computes gradient magnitudes and unit direction vectors via Gaussian derivatives or Generalized
    Boundaries, thins edges along the gradient direction with non-maximum suppression, uses double
    thresholding for getting weak / strong candidate edges and keeps weak edges connected to strong
    edges via hysteresis.
        
    Make sure to include the `channel_axis` in `gradient_kwargs` if the image is not grayscale. 
    Otherwise, specify None, or nothing at all. The kernel size defaults to 3 if not specified by
    `size`. For more information check the signatures of each *_gradients function. 
     
    Args:
        image (np.ndarray): Input array (single-channel or multi-channel when `channel_axis` is
            specified in `gradient_kwargs`).
        
        low_thresh (float): Lower hysteresis threshold interpreted according to `threshold_method`
            
        high_thresh (float): Upper hysteresis threshold interpreted according to `threshold_method`
        
        gradient_kwargs (dict | None, optional): Keyword arguments forwarded to the selected
            gradient function. Defaults to `None` (with `size=3` added if omitted). Check the 
            signatures of the *_gradients functions for the arguments.
            
        gradient_method (str, optional): _Gradient operator used to compute edge magnitudes and
            directions. Supported options are `"gaussian"` and `"generalized_boundaries"`.
            Defaults to `"gaussian"`.
        
        threshold_method (str, optional): Scaling mode for `low_thresh` and `high_thresh`.
            Supported options are `"percentage"` (fractions of the maximum magnitude in `[0, 1]`)
            , `"percentile"` (in the range `[0, 100]`) and `"absolute"`. Defaults to `"percentage"`

        padding_mode (str, optional): NumPy padding mode passed to `np.pad` during non-maximum
            suppression. Defaults to `"symmetric"`.

        interpolation_mode (str, optional): Sub-pixel sampling method used along the gradient
            direction during non-maximum suppression. Supported options are `"nearest"` and
            `"linear"`. Defaults to `"nearest"`.

    Returns:
        np.ndarray: Binary edge map of shape `(*spatial_shape,)` and dtype `np.uint8`, where `1`
        indicates an edge and `0` indicates background.
    """
    kwargs = dict(gradient_kwargs) if gradient_kwargs is not None else {}
    kwargs.setdefault("size", 3)

    # Get gradients
    if gradient_method == "gaussian":
        grad_norm, grad_dir = gaussian_gradients(image, **kwargs)
    elif gradient_method == "generalized_boundaries":
        grad_norm, grad_dir = generalized_boundaries_gradients(image, **kwargs)
    else:
        raise ValueError(f"Unknown gradient_method: {gradient_method!r}. Expected 'gaussian' or 'generalized_boundaries'.")
    
    suppressed = _non_maximum_suppression(
        grad_norm,
        grad_dir,
        padding_mode=padding_mode,
        interpolation_mode=interpolation_mode,
    )
    thresholded = _double_threshold(
        suppressed,
        low_thresh,
        high_thresh,
        threshold_method
    )
    binarized = _hysteresis(thresholded)
    
    return binarized