"""Make photographs of two inspections look alike before a model sees them (S6, national plan 0-2).

Every earlier photograph was taken in 2019-21 and every later one in 2024-25, so anything that
separates the two cameras orders a pair as well as deterioration does. ``equalise`` removes the
cheapest of those cues, the same way for every photograph:

1. crop ``CROP`` off each border (date stamps and frame edges sit there);
2. centre-crop to 4:3 (3:4 for portrait photographs);
3. area-downsample to ``SIZE`` (448 x 336), below every source in the data, so sources of
   different resolution end up alike;
4. grey-world white balance, then one luminance stretch from the ``LOW``-th to the ``HIGH``-th
   percentile (one gain for all channels, so hue is kept);
5. one JPEG round trip at ``QUALITY``.

``degrade`` is the era-swap control: Gaussian blur and a coarse JPEG round trip after equalising.
Applied to the later photograph only, it makes it look older; a measure of deterioration should
barely move, a measure of camera quality should drop toward chance (or flip).
"""

import io

import numpy as np
from PIL import Image, ImageFilter

CROP = 0.06
SIZE = (448, 336)  # landscape; portrait photographs get (336, 448)
LOW, HIGH = 1.0, 99.0
QUALITY = 75
DEGRADE_BLUR = 1.0  # pixels at SIZE
DEGRADE_QUALITY = 40
LUMA = np.array([0.299, 0.587, 0.114])


def _jpeg(image: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _centre_crop(image: Image.Image, aspect: float) -> Image.Image:
    w, h = image.size
    if w / h > aspect:  # too wide
        nw = round(h * aspect)
        left = (w - nw) // 2
        return image.crop((left, 0, left + nw, h))
    nh = round(w / aspect)
    top = (h - nh) // 2
    return image.crop((0, top, w, top + nh))


def equalise(image: Image.Image) -> Image.Image:
    """The photograph cropped, resized, colour-normalised and re-encoded as described above."""
    img = image.convert("RGB")
    w, h = img.size
    dx, dy = int(w * CROP), int(h * CROP)
    img = img.crop((dx, dy, w - dx, h - dy))
    portrait = img.size[1] > img.size[0]
    size = (SIZE[1], SIZE[0]) if portrait else SIZE
    img = _centre_crop(img, size[0] / size[1]).resize(size, Image.Resampling.BOX)
    arr = np.asarray(img, dtype=np.float64)
    means = arr.reshape(-1, 3).mean(axis=0)
    arr = arr * (means.mean() / np.maximum(means, 1e-6))
    luma = arr @ LUMA
    lo, hi = np.percentile(luma, [LOW, HIGH])
    arr = (arr - lo) * (255.0 / max(hi - lo, 1.0))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return _jpeg(img, QUALITY)


def degrade(image: Image.Image) -> Image.Image:
    """Equalised, then blurred and re-encoded coarsely: an older-looking copy (era swap)."""
    img = equalise(image).filter(ImageFilter.GaussianBlur(DEGRADE_BLUR))
    return _jpeg(img, DEGRADE_QUALITY)


TRANSFORMS = {
    "raw": lambda image: image.convert("RGB"),
    "eq": equalise,
    "eqd": degrade,
}
