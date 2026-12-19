from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import io


_REMBG_SESSION = None


def _get_rembg_session():
    """Create one background-removal model session per process, on first use."""
    global _REMBG_SESSION
    if _REMBG_SESSION is None:
        try:
            from rembg import new_session
        except ImportError as exc:
            raise RuntimeError(
                'Background removal requires rembg. Install it with: '
                'python -m pip install "rembg[cpu]"'
            ) from exc
        _REMBG_SESSION = new_session("u2net")
    return _REMBG_SESSION


def _remove_background_pil(image):
    """Return a transparent RGBA image with the background removed."""
    try:
        from rembg import remove
    except ImportError as exc:
        raise RuntimeError(
            'Background removal requires rembg. Install it with: '
            'python -m pip install "rembg[cpu]"'
        ) from exc
    result = remove(image, session=_get_rembg_session())
    if isinstance(result, bytes):
        result = Image.open(io.BytesIO(result))
    return result.convert("RGBA")


def _process_tile(args):
    tile_array, effect, brightness = args
    tile = Image.fromarray(tile_array.astype("uint8"), mode="RGB")

    if effect == "remove_background":
        processed = _remove_background_pil(tile)
        return np.asarray(processed, dtype=np.uint8)
    elif effect == "grayscale":
        processed = tile.convert("L").convert("RGB")
    elif effect == "brightness":
        processed = ImageEnhance.Brightness(tile).enhance(brightness)
    elif effect == "blur":
        processed = tile.filter(ImageFilter.GaussianBlur(radius=2))
    elif effect == "edge":
        processed = tile.filter(ImageFilter.FIND_EDGES)
    else:
        raise ValueError("Unsupported effect")

    return np.asarray(processed, dtype=np.uint8)


def apply_serial(image, effect, brightness=1.35):
    if effect == "remove_background":
        return _remove_background_pil(image.convert("RGB"))
    if effect == "grayscale":
        return image.convert("L").convert("RGB")
    if effect == "brightness":
        return ImageEnhance.Brightness(image).enhance(brightness)
    if effect == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    if effect == "edge":
        return image.filter(ImageFilter.FIND_EDGES)
    raise ValueError("Unsupported effect")


def _make_ranges(length, count):
    edges = np.linspace(0, length, count + 1, dtype=int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(count)]


def apply_parallel(image, effect, brightness=1.35, processes=2, executor=None):
    if processes not in (2, 4):
        raise ValueError("Process count must be 2 or 4")

    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    height = arr.shape[0]
    ranges = _make_ranges(height, processes)

    # Neighboring rows are included for spatial filters to reduce seams.
    halo = 64 if effect == "remove_background" else (8 if effect in ("blur", "edge") else 0)
    tasks = []
    for start, end in ranges:
        expanded_start = max(0, start - halo)
        expanded_end = min(height, end + halo)
        tasks.append((arr[expanded_start:expanded_end, :, :], effect, brightness))

    if executor is None:
        # Fallback for standalone use: create a temporary worker pool.
        with ProcessPoolExecutor(max_workers=processes) as temporary_executor:
            processed_tiles = list(temporary_executor.map(_process_tile, tasks))
    else:
        processed_tiles = list(executor.map(_process_tile, tasks))

    output_parts = []
    for (start, end), processed in zip(ranges, processed_tiles):
        expanded_start = max(0, start - halo)
        crop_start = start - expanded_start
        crop_end = crop_start + (end - start)
        output_parts.append(processed[crop_start:crop_end, :, :])

    output_array = np.concatenate(output_parts, axis=0)
    output_mode = "RGBA" if effect == "remove_background" else "RGB"
    return Image.fromarray(output_array, mode=output_mode)


def calculate_metrics(serial_time, parallel_time, processes):
    speedup = serial_time / parallel_time if parallel_time > 0 else 0.0
    efficiency = (speedup / processes) * 100 if processes > 0 else 0.0
    return {"speedup": speedup, "efficiency": efficiency}
