import numpy as np
import torch
import lpips
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def to_float_rgb(img_rgb: np.ndarray) -> np.ndarray:
    return np.asarray(img_rgb, dtype=np.float64)


def clip_and_round_uint8(arr: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.rint(arr), 0, 255)
    return clipped.astype(np.uint8)


def compute_psnr(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    ref_u8 = clip_and_round_uint8(to_float_rgb(ref_rgb))
    test_u8 = clip_and_round_uint8(to_float_rgb(test_rgb))
    return float(peak_signal_noise_ratio(ref_u8, test_u8, data_range=255))


def compute_ssim(ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
    ref_u8 = clip_and_round_uint8(to_float_rgb(ref_rgb))
    test_u8 = clip_and_round_uint8(to_float_rgb(test_rgb))
    return float(
        structural_similarity(
            ref_u8,
            test_u8,
            data_range=255,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


class LpipsEvaluator:
    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = lpips.LPIPS(net="alex").to(self.device)
        self.model.eval()

    def _to_tensor(self, img_rgb: np.ndarray) -> torch.Tensor:
        arr = to_float_rgb(img_rgb)
        arr = np.clip(arr, 0.0, 255.0)
        normed = (arr / 127.5) - 1.0
        tensor = torch.from_numpy(np.transpose(normed, (2, 0, 1))).unsqueeze(0).float()
        return tensor.to(self.device)

    def score(self, ref_rgb: np.ndarray, test_rgb: np.ndarray) -> float:
        with torch.no_grad():
            t_ref = self._to_tensor(ref_rgb)
            t_test = self._to_tensor(test_rgb)
            val = self.model(t_ref, t_test)
            return float(val.item())
