import numpy as np
from typing import Optional
from .kernels import gaussian_kernel, gaussian_deriv_kernels, generalized_boundaries_kernels
from scipy.signal import convolve

def gaussian_filter(
    image: np.ndarray,
    size: int | tuple[int, ...],
    sigma: Optional[float] = None,
    mode: str = "reflect",
    channel_axis: Optional[int] = None,
    dtype: np.dtype = np.float64,
)-> np.ndarray:
    """Applies a Gaussian filter to an image or N-D volume.

    Args:
        image (np.ndarray): Input image (grayscale or multi-channel with 'channel_axis' set)
        
        size (int | tuple[int, ...]): Kernel window size along each spatial axis. An integer size
            is mirrored along each spatial axis.
        
        sigma (float, optional): Standard deviation of the Gaussian kernel. Defaults to a third of
            the kernel radius `(size // 2) / 3.0` (or the mean across spatial dimensions).
            
        mode (str, optional): NumPy padding mode. Defaults to "reflect".
        
        channel_axis (int, optional): Axis index of channels if present. If `None`, all axes of the
            image are considered spatial. Defaults to `None`.
            
        dtype (np.dtype, optional): Data type of the output. Defaults to np.float64.

    Returns:
        np.ndarray: The filtered image, with the same shape as the input.
    """
    image = np.asarray(image, dtype=dtype)
    if image.ndim == 0:
        raise ValueError("`image` must have at least one dimension")
    
    if channel_axis is not None:
        if not isinstance(channel_axis, (int, np.integer)):
            raise TypeError("'channel_axis' must be an integer or None.")
        if not (-image.ndim <= channel_axis < image.ndim):
            raise ValueError(f"'channel_axis' ({channel_axis}) is out of bounds for image with {image.ndim} dimensions.")
        
        channel_axis = channel_axis % image.ndim
        spatial_axes = [ax for ax in range(image.ndim) if ax != channel_axis]
        spatial_shape = tuple(image.shape[ax] for ax in spatial_axes)
        
        perm =(*spatial_axes, channel_axis)
        inv_perm = tuple(np.argsort(perm))
    else:
        spatial_shape = image.shape
    
    n_spatial = len(spatial_shape)
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        size = (int(size),) * n_spatial
    else:
        size = tuple(size)
        
    if len(size) != n_spatial:
        raise ValueError(f"'size' must have {n_spatial} values to match spatial dimensions {spatial_shape}.")
    
    # Define the kernel
    pad_width = tuple((s // 2, s // 2) for s in size)
    kernel = gaussian_kernel(size=size, sigma=sigma, dtype=dtype)

    # Pad + apply filter when there is a channel axis.
    if channel_axis is not None:
        transposed = np.transpose(image, perm)
        padded = np.pad(transposed, pad_width=(*pad_width, (0, 0)), mode=mode,)
        out = np.empty_like(transposed, dtype=dtype)

        for c in range(transposed.shape[-1]):
            out[..., c] = convolve(padded[..., c], kernel, mode="valid")

        return np.transpose(out, inv_perm)

    # Pad + apply filter on grayscale image
    padded = np.pad(image, pad_width=pad_width, mode=mode)
    return convolve(padded, kernel, mode="valid")

def gaussian_gradients(
    image: np.ndarray,
    size: int | tuple[int, ...],
    sigma: Optional[float] = None,
    mode: str = "reflect",
    channel_axis: Optional[int] = None,
    eps: float = 1e-12,
    dtype: np.dtype = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes first-order Gaussian derivative gradient magnitudes and vectors.

    For single-channel inputs, computes the Euclidean norm and normalized gradient vector
    directly across spatial axes. For multi-channel inputs (`channel_axis` is not None),
    aggregates per-channel spatial gradients via the structure tensor, returning
    the square root of its largest eigenvalue, the gradient norm and the corresponding principal
    eigenvector as the normalized gradient vector.

    Args:
        image (np.ndarray): Input array (single-channel or multi-channel with `channel_axis` set).
        
        size (int | tuple[int, ...]): Kernel window size along each spatial axis. An integer size
            is mirrored across all spatial axes. Should be positive odd values.
        
        sigma (float, optional): Standard deviation of the Gaussian kernel. Defaults to `None`
            (inferred as the mean of `(s // 2) / 3.0` across spatial dimensions).
        
        mode (str, optional): NumPy padding mode passed to `np.pad`. Defaults to `"reflect"`.
        
        channel_axis (int, optional): Axis index of channels if present. If `None`, all axes are
            treated as spatial. Defaults to `None`.
        
        eps (float, optional): Threshold below which gradient direction vectors are zeroed out to
            avoid division by zero or noisy directions. Defaults to `1e-12`.
        
        dtype (np.dtype, optional): Floating-point data type for computation and outputs. Defaults
            to `np.float64`.

    Returns:
        tuple[np.ndarray, np.ndarray]: A `(grad_norm, grad_dir)` pair where:
            - `grad_norm` has shape `(*spatial_shape,)` containing gradient magnitudes.
            - `grad_dir` has shape `(*spatial_shape, n_spatial)` containing unit spatial
              direction vectors (or zeros where `grad_norm <= eps`).
    """
    image = np.asarray(image, dtype=dtype)
    if image.ndim == 0:
        raise ValueError("`image` must have at least one dimension")

    if channel_axis is not None:
        if isinstance(channel_axis, bool) or not isinstance(channel_axis, (int, np.integer)):
            raise TypeError("'channel_axis' must be an integer or None.")
        if not (-image.ndim <= channel_axis < image.ndim):
            raise ValueError(
                f"'channel_axis' ({channel_axis}) is out of bounds for image with {image.ndim} dimensions."
            )

        channel_axis = channel_axis % image.ndim
        spatial_axes = [ax for ax in range(image.ndim) if ax != channel_axis]
        spatial_shape = tuple(image.shape[ax] for ax in spatial_axes)
        perm = (*spatial_axes, channel_axis)
    else:
        spatial_shape = image.shape

    n_spatial = len(spatial_shape)
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        size = (int(size),) * n_spatial
    else:
        size = tuple(size)

    if len(size) != n_spatial:
        raise ValueError(
            f"'size' must have {n_spatial} values to match spatial dimensions {spatial_shape}."
        )

    # Get the kernels
    pad_width = tuple((s // 2, s // 2) for s in size)
    kernels = gaussian_deriv_kernels(size=size, sigma=sigma, dtype=dtype)

    # When there are multiple channels:
    # Pad the image, compute gradients per channel, and aggregate via the structure tensor.
    if channel_axis is not None:
        transposed = np.transpose(image, perm)
        padded = np.pad(transposed, pad_width=(*pad_width, (0, 0)), mode=mode)

        # Shape: (*spatial_shape, C = n_channels, D = n_spatial)
        grad = np.empty((*transposed.shape, n_spatial), dtype=dtype)

        # Apply each derivative filter (per spatial axis) across all channels.
        for d, kernel in enumerate(kernels):
            for c in range(transposed.shape[-1]):
                grad[..., c, d] = convolve(padded[..., c], kernel, mode="valid")

        # For each spatial position p, G_p = grad[p, :, :] has shape (C, D), where row c is
        # channel c's gradient vector g_c in R^D.
        # G_p^T @ G_p is a D x D matrix whose (x1, x2) entry is sum_c g_{c, x1} * g_{c, x2}
        # (inner product across channels between derivative axes x1 and x2).
        # The eigenvector for the largest eigenvalue gives unit vector v in R^D maximizing
        # sum_c (g_c . v)^2, and sqrt(lambda_max) is the combined gradient norm along v.
        structure_tensors = np.swapaxes(grad, -1, -2) @ grad

        eigen_vals, eigen_vecs = np.linalg.eigh(structure_tensors)
        grad_norm = np.sqrt(np.maximum(eigen_vals[..., -1], 0.0))
        grad_dir = np.where(grad_norm[..., np.newaxis] > eps, eigen_vecs[..., :, -1], 0.0)
        
        # Disambiguate +/- eigenvector sign so grad_dir points toward net intensity increase
        net_grad = np.sum(grad, axis=-2)  # shape: (*spatial_shape, n_spatial)
        alignment = np.sum(grad_dir * net_grad, axis=-1, keepdims=True)
        grad_dir = np.where(alignment < 0, -grad_dir, grad_dir)
        
        return grad_norm, grad_dir

    # When there's only one channel.
    padded = np.pad(image, pad_width=pad_width, mode=mode)

    grad = np.empty((*spatial_shape, n_spatial), dtype=dtype)
    for d, kernel in enumerate(kernels):
        grad[..., d] = convolve(padded, kernel, mode="valid")

    grad_norm = np.linalg.norm(grad, axis=-1)
    grad_dir = np.divide(
        grad,
        grad_norm[..., np.newaxis],
        out=np.zeros_like(grad, dtype=dtype),
        where=grad_norm[..., np.newaxis] > eps,
    )

    return grad_norm, grad_dir

def generalized_boundaries_gradients(
    image: np.ndarray,
    size: int | tuple[int, ...],
    epsilon: float = 1.0,
    sigma: Optional[float] = None,
    mode: str = "reflect",
    channel_axis: Optional[int] = None,
    eps: float = 1e-12,
    dtype: np.dtype = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes magnitudes and unit normal directions with the generalized boundaries kernels.
    Paper https://arxiv.org/abs/1202.3684 

    Applies `gen_boundaries_kernels` along each spatial axis. For single-channel inputs,
    returns the Euclidean norm and normalized gradient vector. For multi-channel inputs
    (`channel_axis` is not None), aggregates per-channel directional responses via the
    structure tensor, returning the square root of its largest eigenvalue as the gradient norm
    and its principal eigenvector as the normalized gradient vector.

    Args:
        image (np.ndarray): Input array (single-channel or multi-channel with `channel_axis` set).
        
        size (int | tuple[int, ...]): Kernel window size along each spatial axis. An integer
            size is mirrored across all spatial axes. Should be positive odd values.
        
        epsilon (float, optional): Parameter to the generalized gaussian kernels. Radius of the
            disc or hyper-ball in the step-function-like model they describe. Defaults to 1.0.
            
        sigma (float | tuple[float, ...], optional): Standard deviation of the Gaussian kernel.
            Defaults to `None` (inferred as the mean of `(s // 2) / 3.0` across spatial dimensions).
        
        mode (str, optional): NumPy padding mode passed to `np.pad`. Defaults to `"reflect"`.
        
        channel_axis (int, optional): Axis index of channels if present. If `None`, all axes are
            treated as spatial. Defaults to `None`.
        
        eps (float, optional): Threshold below which grad vectors are zeroed out. Defaults to
            `1e-12`.
        
        dtype (np.dtype, optional): Floating-point data type for computation and outputs. Defaults
            to `np.float64`.

    Returns:
        tuple[np.ndarray, np.ndarray]: A `(grad_norm, grad_dir)` pair where:
            - `grad_norm` has shape `(*spatial_shape,)` containing gradient norms.
            - `grad_dir` has shape `(*spatial_shape, n_spatial)` containing unit gradient
                vectors (or zeros where `grad_norm <= eps`).
    """
    image = np.asarray(image, dtype=dtype)
    if image.ndim == 0:
        raise ValueError("`image` must have at least one dimension")

    if channel_axis is not None:
        if isinstance(channel_axis, bool) or not isinstance(channel_axis, (int, np.integer)):
            raise TypeError("'channel_axis' must be an integer or None.")
        if not (-image.ndim <= channel_axis < image.ndim):
            raise ValueError(
                f"'channel_axis' ({channel_axis}) is out of bounds for image with {image.ndim} dimensions."
            )

        channel_axis = channel_axis % image.ndim
        spatial_axes = [ax for ax in range(image.ndim) if ax != channel_axis]
        spatial_shape = tuple(image.shape[ax] for ax in spatial_axes)
        perm = (*spatial_axes, channel_axis)
    else:
        spatial_shape = image.shape

    n_spatial = len(spatial_shape)
    if isinstance(size, (int, np.integer)) and not isinstance(size, bool):
        size = (int(size),) * n_spatial
    else:
        size = tuple(size)

    if len(size) != n_spatial:
        raise ValueError(
            f"'size' must have {n_spatial} values to match spatial dimensions {spatial_shape}."
        )

    # Get the kernels
    pad_width = tuple((s // 2, s // 2) for s in size)
    kernels = generalized_boundaries_kernels(size=size, epsilon=epsilon, sigma=sigma, dtype=dtype)

    # When there are multiple channels:
    # Pad the image, compute gradients per channel, and aggregate via the structure tensor.    
    if channel_axis is not None:
        transposed = np.transpose(image, perm)
        padded = np.pad(transposed, pad_width=(*pad_width, (0, 0)), mode=mode)

        # Shape: (*spatial_shape, C = n_channels, D = n_spatial)
        grad = np.empty((*transposed.shape, n_spatial), dtype=dtype)

        for d, kernel in enumerate(kernels):
            for c in range(transposed.shape[-1]):
                grad[..., c, d] = convolve(padded[..., c], kernel, mode="valid")

        # For each spatial position p, G_p = grad[p, :, :] has shape (C, D), where row c is
        # channel c's gradient vector g_c in R^D.
        # G_p^T @ G_p is a D x D matrix whose (x1, x2) entry is sum_c g_{c, x1} * g_{c, x2}
        # (inner product across channels between derivative axes x1 and x2).
        # The eigenvector for the largest eigenvalue gives unit vector v in R^D maximizing
        # sum_c (g_c . v)^2, and sqrt(lambda_max) is the combined gradient norm along v.
        structure_tensors = np.swapaxes(grad, -1, -2) @ grad

        eigen_vals, eigen_vecs = np.linalg.eigh(structure_tensors)
        grad_norm = np.sqrt(np.maximum(eigen_vals[..., -1], 0.0))
        grad_dir = np.where(grad_norm[..., np.newaxis] > eps, eigen_vecs[..., :, -1], 0.0)

        # Disambiguate +/- eigenvector sign so grad_dir points toward net intensity increase
        net_grad = np.sum(grad, axis=-2)  # shape: (*spatial_shape, n_spatial)
        alignment = np.sum(grad_dir * net_grad, axis=-1, keepdims=True)
        grad_dir = np.where(alignment < 0, -grad_dir, grad_dir)
            
        return grad_norm, grad_dir

    # When there's only one channel.
    padded = np.pad(image, pad_width=pad_width, mode=mode)

    grad = np.empty((*spatial_shape, n_spatial), dtype=dtype)
    for d, kernel in enumerate(kernels):
        grad[..., d] = convolve(padded, kernel, mode="valid")

    grad_norm = np.linalg.norm(grad, axis=-1)
    grad_dir = np.divide(
        grad,
        grad_norm[..., np.newaxis],
        out=np.zeros_like(grad, dtype=dtype),
        where=grad_norm[..., np.newaxis] > eps,
    )

    return grad_norm, grad_dir