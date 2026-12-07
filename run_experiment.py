from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from src.denoise import (
    FILTER_CANDIDATES,
    GAUSSIAN_SIGMAS,
    SP_AMOUNTS,
    add_gaussian_noise_rgb,
    add_sp_noise_rgb,
    measure_filter_ms,
)
from src.metrics import LpipsEvaluator, compute_psnr, compute_ssim


def load_kodak_images(kodak_dir: Path) -> dict[str, np.ndarray]:
    images = {}
    for i in range(1, 25):
        name = f"kodim{i:02d}.png"
        path = kodak_dir / name
        if not path.exists():
            raise FileNotFoundError(f"Eksik görüntü: {path}")
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Okunamayan görüntü: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images[name] = rgb
    return images


def build_noise_conditions() -> list[tuple[str, float]]:
    conditions = [("gaussian", float(s)) for s in GAUSSIAN_SIGMAS]
    conditions += [("sp", float(a)) for a in SP_AMOUNTS]
    return conditions


def generate_noisy_set(
    images: dict[str, np.ndarray],
    img_names: list[str],
    noise_type: str,
    level: float,
    seed: int = 2026,
) -> dict[str, np.ndarray]:
    # Her gürültü koşulu için aynı tohum dizisiyle deterministik bozulma üretimi
    rng = np.random.default_rng(seed)
    noisy_map = {}
    for name in img_names:
        clean = images[name]
        if noise_type == "gaussian":
            noisy_map[name] = add_gaussian_noise_rgb(clean, level, rng)
        elif noise_type == "sp":
            noisy_map[name] = add_sp_noise_rgb(clean, level, rng)
        else:
            raise ValueError(f"Geçersiz gürültü türü: {noise_type}")
    return noisy_map


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    kodak_dir = base_dir / "data" / "kodak"
    results_dir = base_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    images = load_kodak_images(kodak_dir)
    all_names = [f"kodim{i:02d}.png" for i in range(1, 25)]
    tune_names = all_names[:4]    # kodim01 - kodim04 (4 ayar görüntüsü)
    test_names = all_names[4:]    # kodim05 - kodim24 (20 test görüntüsü)

    lpips_eval = LpipsEvaluator(device="cpu")
    conditions = build_noise_conditions()

    selected_rows = []
    per_image_rows = []

    for cond_idx, (noise_type, level) in enumerate(conditions):
        cond_seed = 2026 + cond_idx * 100
        tune_noisy = generate_noisy_set(images, tune_names, noise_type, level, seed=cond_seed)
        test_noisy = generate_noisy_set(images, test_names, noise_type, level, seed=cond_seed)

        print(f"=== Koşul: {noise_type} | düzey: {level} ===")

        best_params_for_cond = {}
        for filter_name, candidates in FILTER_CANDIDATES.items():
            best_param = None
            best_tune_psnr = -np.inf

            for param in candidates:
                tune_psnrs = []
                for name in tune_names:
                    filtered, _ = measure_filter_ms(tune_noisy[name], filter_name, param, repeats=1)
                    tune_psnrs.append(compute_psnr(images[name], filtered))
                mean_psnr = float(np.mean(tune_psnrs))
                if mean_psnr > best_tune_psnr:
                    best_tune_psnr = mean_psnr
                    best_param = param

            best_params_for_cond[filter_name] = best_param
            selected_rows.append(
                {
                    "noise_type": noise_type,
                    "level": level,
                    "filter": filter_name,
                    "selected_param": best_param,
                    "tune_mean_psnr_db": round(best_tune_psnr, 4),
                }
            )
            print(f"  {filter_name:10s} -> en iyi param: {best_param} (ayar ort. PSNR: {best_tune_psnr:.2f} dB)")

        # 20 test görüntüsünde değerlendirme: önce 'NoFilter', sonra seçilen parametrelerle filtreler
        for name in test_names:
            clean = images[name]
            noisy = test_noisy[name]

            per_image_rows.append(
                {
                    "image": name,
                    "noise_type": noise_type,
                    "level": level,
                    "filter": "NoFilter",
                    "param": "none",
                    "psnr_db": compute_psnr(clean, noisy),
                    "ssim": compute_ssim(clean, noisy),
                    "lpips": lpips_eval.score(clean, noisy),
                    "time_ms": 0.0,
                }
            )

            for filter_name, best_param in best_params_for_cond.items():
                filtered_rgb, med_ms = measure_filter_ms(noisy, filter_name, best_param, repeats=5)
                per_image_rows.append(
                    {
                        "image": name,
                        "noise_type": noise_type,
                        "level": level,
                        "filter": filter_name,
                        "param": best_param,
                        "psnr_db": compute_psnr(clean, filtered_rgb),
                        "ssim": compute_ssim(clean, filtered_rgb),
                        "lpips": lpips_eval.score(clean, filtered_rgb),
                        "time_ms": med_ms,
                    }
                )

    df_selected = pd.DataFrame(selected_rows)
    df_per_image = pd.DataFrame(per_image_rows)

    df_selected.to_csv(results_dir / "selected_params.csv", index=False)
    df_per_image.to_csv(results_dir / "test_per_image.csv", index=False)

    summary_rows = []
    for (noise_type, level, filter_name, param), grp in df_per_image.groupby(
        ["noise_type", "level", "filter", "param"], sort=False
    ):
        summary_rows.append(
            {
                "noise_type": noise_type,
                "level": level,
                "filter": filter_name,
                "param": param,
                "psnr_mean": grp["psnr_db"].mean(),
                "psnr_std": grp["psnr_db"].std(ddof=1),
                "ssim_mean": grp["ssim"].mean(),
                "ssim_std": grp["ssim"].std(ddof=1),
                "lpips_mean": grp["lpips"].mean(),
                "lpips_std": grp["lpips"].std(ddof=1),
                "time_ms_mean": grp["time_ms"].mean(),
                "time_ms_std": grp["time_ms"].std(ddof=1),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(results_dir / "test_summary.csv", index=False)
    print("Tamamlandı! Çıktılar 'results/' klasörüne kaydedildi.")


if __name__ == "__main__":
    main()
