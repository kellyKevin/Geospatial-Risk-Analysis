import numpy as np

def calculate_ndvi(red_band, nir_band):
    """Calculates Normalized Difference Vegetation Index (NDVI)."""
    return (nir_band - red_band) / (nir_band + red_band + 1e-8)

def extract_spatial_features(image_patch):
    """Placeholder for spatial feature extraction (e.g., texture, mean)."""
    return {
        'mean': np.mean(image_patch),
        'std': np.std(image_patch),
        'max': np.max(image_patch)
    }

if __name__ == "__main__":
    # Example usage
    red = np.array([0.1, 0.2, 0.3])
    nir = np.array([0.5, 0.6, 0.7])
    ndvi = calculate_ndvi(red, nir)
    print(f"Calculated NDVI: {ndvi}")
