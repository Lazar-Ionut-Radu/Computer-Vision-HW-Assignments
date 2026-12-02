import numpy as np
from typing import Optional

def gaussian_kernel(
    size: int | tuple[int, ...],
    sigma: Optional[float] = None,
    dtype: Optional[np.dtype] = np.float64
) -> np.ndarray:
    """Generates a normalzied Gaussian kernel.

    Args:
        size (int | list[int, ...]): Kernel size of arbitrary dimensionality. An integer creates a
            1D kernel; a list specifies the size along each kernel.

        sigma (float | None, optional):Standard deviation of the Gaussian distribution. Must be
            positive. Defaults to `(size // 2) / 3` (or the mean across dimensions if `size` is a
            tuple), fitting ~3 std from the center to each window edge. `None` has the same effect.
            
        dtype (np.dtype, optional): Data type of the kernel elements. Defaults to  np.float64.

    Returns:
        np.ndarray: Gaussian kernel with the specified shape, standard deviation and data type, normalized so that its elements sum up to 1.
    """
    if isinstance(size, (int, np.integer)):
        size = (int(size),)
    else:
        size = tuple(size)
        
    if len(size) == 0 or any(s <= 0 for s in size):
        raise ValueError("Kernel dimensions must be positive.")
        
    if sigma is None:
        sigma = float(np.mean([(s // 2) / 3.0 for s in size]))
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")
        
    axes = [np.arange(s, dtype=dtype) - (s - 1) / 2 for s in size]
    grids = np.meshgrid(*axes, indexing="ij")
    
    sq_dists = sum(g**2 for g in grids)
    kernel = np.exp(-sq_dists / (2 * sigma**2))
    kernel /= kernel.sum()
    
    return kernel.astype(dtype)

def gaussian_deriv_kernels(
    size: int | tuple[int, ...],
    sigma: Optional[float | None] = None,
    dtype: Optional[np.dtype] = np.float64
) -> tuple[np.ndarray, ...]:
    """Returns the first order derivatives of a normalized Gaussian kernel.

    Args:
        size (int | tuple[int, ...]): Kernel size of arbitrary dimensionality. An integer creates a
            1D kernel; a list specifies the size along each kernel.
            
        sigma (float | None, optional): Standard deviation of the Gaussian distribution. Must be
            positive. Defaults to `(size // 2) / 3` (or the mean across dimensions if `size` is a
            tuple), fitting ~3 std from the center to each window edge. `None` has the same effect.
        
        dtype (np.dtype, optional): Data type of the kernel elements. Defaults to np.float64.

    Returns:
        tuple[np.ndarray, ...]: A tuple with the first-order Gaussian derivative kernels.
    """
    if isinstance(size, (int, np.integer)):
        size = (int(size),)
    else:
        size = tuple(size)
    
    if len(size) == 0 or any(s <= 0 for s in size):
        raise ValueError("Kernel dimensions must be positive.")
    
    if sigma is None:
        sigma = float(np.mean([(s // 2) / 3.0 for s in size]))
    if sigma <= 0:
        raise ValueError("Sigma must be positive.")
    
    axes = [np.arange(s, dtype=dtype) - (s-1) / 2 for s in size]
    grids = np.meshgrid(*axes, indexing="ij")
    
    sq_dists = sum(g**2 for g in grids)
    gaussian = np.exp(-sq_dists / (2 * sigma**2))
    gaussian /= gaussian.sum()
    
    derivs = tuple(-grid / sigma**2 * gaussian for grid in grids)
    return derivs

def generalized_boundaries_kernels(
    size: int | tuple[int, ...],
    epsilon: float = 1.0,
    sigma: Optional[float] = None,
    dtype: Optional[np.dtype] = np.float64,
) -> tuple[np.ndarray, ...]:
    """Constructs N-D Generalized Boundaries (Gb) step-disk kernels from this paper: 
    https://arxiv.org/abs/1202.3684

    Args:
        size (int | tuple[int, ...]): Window size along each spatial axis (positive odd integers).
            A single int broadcasts across all axes.
            
        epsilon (float = 1.0): Projection disk/hyper-ball radius controlling step sharpness.
        
        sigma (float, optional): Standard deviation of the Gaussian weighting. Defaults to a third
            of the mean window radius (or the mean across dimensions if `size` is a tuple).
        
        dtype (np.ndarray, optional): Data type for the output kernels. Defaults to np.float64.

    Returns:
        tuple[np.ndarray, ...]: Tuple of D kernels (one per spatial axis), each with shape `size`.
    """
    if isinstance(size, (int, np.integer)):
        size = (int(size),)
    else:
        size = tuple(size)
    
    if len(size) == 0 or any(s <= 0 or s % 2 == 0 for s in size):
        raise ValueError("'size' must contain positive odd integers.")
    if epsilon <= 0:
        raise ValueError("'epsilon' must be positive.")
    
    radii = [s // 2 for s in size]
    if sigma is None:
        sigma = float(np.mean(radii)) / 3.0
    if sigma <= 0:
        raise ValueError("'sigma' must be positive.")
    
    axes = [np.arange(-r, r + 1, dtype=dtype) for r in radii]
    grids = np.meshgrid(*axes, indexing="ij")
    
    # Dist from the window center
    dist = np.sqrt(sum(g**2 for g in grids))
    
    # Gaussian weights g.
    gaussian = np.exp(-(dist**2) / (2.0 * sigma**2))
    gaussian /= gaussian.sum()
    
    # Projected 
    scale = np.minimum(1.0, epsilon / np.maximum(dist, 1e-12))
    projected = [g * scale for g in grids]
    
    kernels = tuple(((gaussian**2) * p / np.sum((gaussian * p) ** 2)).astype(dtype) for p in projected)
    return kernels
