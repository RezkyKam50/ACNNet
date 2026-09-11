import numpy as np
import matplotlib.pyplot as plt
import rasterio
from pathlib import Path
from scipy.ndimage import sobel

def sobel_filter(data):
    """Apply Sobel edge detection and return normalized result."""
    # Replace NaNs with 0 for filtering
    filled = np.where(np.isnan(data), 0, data)
    sx = sobel(filled, axis=0)
    sy = sobel(filled, axis=1)
    magnitude = np.hypot(sx, sy)
    return norm(magnitude)

dataset_path = "./datasets/sen1floods11_v1.1/data"
filename = "Bolivia_294583"
dem_path   = f"{dataset_path}/CopernicusDEM/{filename}_DEM.tif"
jrc_path   = f"{dataset_path}/JRCWaterHand/{filename}_JRCWaterHand.tif"
sentinel1  = f"{dataset_path}/S1GRDHand/{filename}_S1Hand.tif"
sentinel2  = f"{dataset_path}/S2L1CHand/{filename}_S2Hand.tif"
Path("plots").mkdir(exist_ok=True)

def read_band(path, band=1):
    with rasterio.open(path) as src:
        data = src.read(band).astype(float)
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
    return data

def norm(band, lo=2, hi=98):
    """Percentile stretch only — no color tinting."""
    mn, mx = np.nanpercentile(band, lo), np.nanpercentile(band, hi)
    return np.clip((band - mn) / (mx - mn + 1e-9), 0, 1)

def make_rgb(r, g, b):
    """Stack three bands into a true-color RGB array."""
    return np.stack([norm(r), norm(g), norm(b)], axis=-1)

def save(name, data, cmap=None):
    h, w = data.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    if cmap:
        ax.imshow(data, cmap=cmap)
    else:
        ax.imshow(np.clip(data, 0, 1))
    ax.axis("off")
    plt.savefig(f"plots/{filename}_{name}.png", dpi=100, pad_inches=0)
    plt.close()
    print(f"Saved {name}")

# DEM & JRC — false-color is appropriate here (physical meaning)
save("dem", read_band(dem_path, 1),  "terrain")
save("jrc", read_band(jrc_path, 1),  "Blues")

# SAR — grayscale, no tinting
save("s1_vv", norm(read_band(sentinel1, 1)), cmap="gray")
save("s1_vh", norm(read_band(sentinel1, 2)), cmap="gray")

# Sentinel-2 — true RGB composite (bands 4=R, 3=G, 2=B)
save("s2_truecolor", make_rgb(
    read_band(sentinel2, 4),   # Red
    read_band(sentinel2, 3),   # Green
    read_band(sentinel2, 2),   # Blue
))

# Sentinel-2 — false color infrared (NIR=R, Red=G, Green=B)
save("s2_falsecolor_nir", make_rgb(
    read_band(sentinel2, 8),   # NIR → Red channel
    read_band(sentinel2, 4),   # Red → Green channel
    read_band(sentinel2, 3),   # Green → Blue channel
))

# Sentinel-2 — SWIR false color (SWIR1=R, NIR=G, Red=B) — good for flood/burn mapping
save("s2_falsecolor_swir", make_rgb(
    read_band(sentinel2, 12),  # SWIR1 → Red channel
    read_band(sentinel2, 8),   # NIR   → Green channel
    read_band(sentinel2, 4),   # Red   → Blue channel
))

# SAR VV — Sobel edge detection
save("s1_vv_sobel", sobel_filter(read_band(sentinel1, 1)), cmap="gray")

# Sentinel-2 true color — Sobel on each channel, then recombine
r = sobel_filter(read_band(sentinel2, 4))
g = sobel_filter(read_band(sentinel2, 3))
b = sobel_filter(read_band(sentinel2, 2))
save("s2_truecolor_sobel", np.stack([r, g, b], axis=-1))

# Individual bands as grayscale (raw sensor output)
for band_num, band_name in [(2,"blue"),(3,"green"),(4,"red"),(8,"nir"),(12,"swir1"),(13,"swir2")]:
    save(f"s2_{band_name}_raw", norm(read_band(sentinel2, band_num)), cmap="gray")