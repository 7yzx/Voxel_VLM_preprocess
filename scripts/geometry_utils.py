import numpy as np

def apply_radial_log_mapping(coords: np.ndarray, r_max: float) -> np.ndarray:
    """
    Apply radial spherical log mapping to coordinate points and normalize to [-1.0, 1.0].
    Preserves ray direction vectors and compresses radial distance logarithmically.
    Defensively clips coordinates to [-1.0, 1.0] to guard against float rounding errors.
    """
    r = np.linalg.norm(coords, axis=1, keepdims=True)
    r_safe = np.where(r == 0, 1e-6, r)
    r_prime = np.log1p(r)
    coords_log = (coords / r_safe) * r_prime
    r_prime_max = np.log1p(r_max)
    # Normalize and defensively clip to [-1.0, 1.0]
    return np.clip(coords_log / r_prime_max, -1.0, 1.0)
