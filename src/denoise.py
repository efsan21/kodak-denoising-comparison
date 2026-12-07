import time
import cv2
import numpy as np
from skimage.util import random_noise
from src.metrics import clip_and_round_uint8, to_float_rgb


GAUSSIAN_SIGMAS = [10, 25, 50]
SP_AMOUNTS = [0.05, 0.10, 0.20]

FILTER_CANDIDATES = {
    "Gaussian": [3, 5, 7],
    "Median": [3, 5, 7],
    "Bilateral": [25, 50, 75],
    "NLM": [5, 10, 15, 20],
}


def add_gaussian_noise_rgb(clean_rgb: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    clean_f = to_float_rgb(clean_rgb)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=clean_f.shape)
    return clip_and_round_uint8(clean_f + noise)


def add_sp_noise_rgb(clean_rgb: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    clean_u8 = clip_and_round_uint8(to_float_rgb(clean_rgb))
    noisy_float = random_noise(clean_u8, mode="s&p", amount=float(amount), rng=rng)
    return clip_and_round_uint8(noisy_float * 255.0)


def apply_filter_rgb(noisy_rgb: np.ndarray, filter_name: str, param) -> np.ndarray:
    img_u8 = clip_and_round_uint8(to_float_rgb(noisy_rgb))
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    if filter_name == "Gaussian":
        k = int(param)
        out_bgr = cv2.GaussianBlur(img_bgr, (k, k), 0)
    elif filter_name == "Median":
        k = int(param)
        out_bgr = cv2.medianBlur(img_bgr, k)
    elif filter_name == "Bilateral":
        sc = float(param)
        ss = float(param)
        out_bgr = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=sc, sigmaSpace=ss)
    elif filter_name == "NLM":
        h = float(param)
        out_bgr = cv2.fastNlMeansDenoisingColored(img_bgr, None, h, h, 7, 21)
    else:
        raise ValueError(f"Bilinmeyen filtre: {filter_name}")

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def measure_filter_ms(noisy_rgb: np.ndarray, filter_name: str, param, repeats: int = 5) -> tuple[np.ndarray, float]:
    times_ms = []
    out_rgb = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out_rgb = apply_filter_rgb(noisy_rgb, filter_name, param)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)
    return out_rgb, float(np.median(times_ms))
