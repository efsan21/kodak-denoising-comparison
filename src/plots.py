from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.denoise import add_gaussian_noise_rgb, add_sp_noise_rgb, apply_filter_rgb


def format_mean_std(mean_val: float, std_val: float, decimals: int = 2) -> str:
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def build_markdown_tables(df_sel: pd.DataFrame, df_sum: pd.DataFrame, out_md: Path) -> None:
    lines = []
    lines.append("# Proje 5 — Deneysel Özet Tabloları (Kodak Veri Seti)")
    lines.append("")
    lines.append("- Ayar görüntüleri (4 görüntü): `kodim01.png` – `kodim04.png`")
    lines.append("- Test görüntüleri (20 görüntü): `kodim05.png` – `kodim24.png` (raporlanan değerler: ortalama ± std)")
    lines.append("")
    lines.append("## 1. Seçilen Filtre Parametreleri (Ayar Seti: kodim01–kodim04)")
    lines.append("")
    lines.append("| Gürültü Türü | Düzey | Gaussian (k) | Median (k) | Bilateral (σc=σs) | NLM (h) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for (ntype, lvl), grp in df_sel.groupby(["noise_type", "level"], sort=False):
        pmap = dict(zip(grp["filter"], grp["selected_param"]))
        lines.append(
            f"| {ntype} | {lvl:g} | {pmap.get('Gaussian', '-')} | {pmap.get('Median', '-')} | "
            f"{pmap.get('Bilateral', '-')} | {pmap.get('NLM', '-')} |"
        )

    lines.append("")
    lines.append("## 2. Test Seti Sonuçları (kodim05–kodim24, n=20)")
    lines.append("")
    lines.append(
        "| Gürültü Türü | Düzey | Filtre | Parametre | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Süre (ms) ↓ |"
    )
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    for _, r in df_sum.iterrows():
        lines.append(
            f"| {r['noise_type']} | {r['level']:g} | {r['filter']} | {r['param']} | "
            f"{format_mean_std(r['psnr_mean'], r['psnr_std'], 2)} | "
            f"{format_mean_std(r['ssim_mean'], r['ssim_std'], 4)} | "
            f"{format_mean_std(r['lpips_mean'], r['lpips_std'], 4)} | "
            f"{format_mean_std(r['time_ms_mean'], r['time_ms_std'], 2)} |"
        )

    md_text = "\n".join(lines) + "\n"
    out_md.write_text(md_text, encoding="utf-8")
    print(md_text)


def plot_psnr_vs_time(df_sum: pd.DataFrame, out_png: Path) -> None:
    filtered_df = df_sum[df_sum["filter"] != "NoFilter"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)

    panels = [
        ("gaussian", "Gauss Gürültüsü (σ = 10, 25, 50)"),
        ("sp", "Tuz-Biber Gürültüsü (d = 0.05, 0.10, 0.20)"),
    ]

    markers = {"Gaussian": "o", "Median": "s", "Bilateral": "^", "NLM": "D"}
    level_styles = {0: ":", 1: "--", 2: "-"}

    for ax, (ntype, title) in zip(axes, panels):
        sub = filtered_df[filtered_df["noise_type"] == ntype]
        levels = sorted(sub["level"].unique())

        for filter_name, fgrp in sub.groupby("filter", sort=False):
            fgrp = fgrp.sort_values("level").reset_index(drop=True)
            ax.plot(
                fgrp["time_ms_mean"],
                fgrp["psnr_mean"],
                marker=markers.get(filter_name, "o"),
                linestyle="-",
                label=f"{filter_name}",
            )
            for idx, row in fgrp.iterrows():
                ax.annotate(
                    f"L{idx+1} ({row['level']:g})",
                    (row["time_ms_mean"], row["psnr_mean"]),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8,
                )

        ax.set_title(f"{title} — Kodak (24 görüntü; test n=20)")
        ax.set_xlabel("İşlenme Süresi (ms, 5 tekrar medyanının ortalaması)")
        ax.set_ylabel("PSNR (dB, ↑ yüksek iyi)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(title="Filtre")

    fig.suptitle("İşlenme Süresine Karşı PSNR — Veri Seti: Kodak", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def make_zoom_grid(
    clean_rgb: np.ndarray,
    noisy_rgb: np.ndarray,
    best_params: dict,
    title: str,
    out_png: Path,
) -> None:
    h, w, _ = clean_rgb.shape
    crop_h, crop_w = 120, 120
    y0 = max(0, (h // 2) - (crop_h // 2))
    x0 = max(0, (w // 2) - (crop_w // 2))
    y1, x1 = y0 + crop_h, x0 + crop_w

    panels = [("Referans", clean_rgb), ("Filtre Yok", noisy_rgb)]
    for fname in ["Gaussian", "Median", "Bilateral", "NLM"]:
        out_img = apply_filter_rgb(noisy_rgb, fname, best_params[fname])
        panels.append((f"{fname} (p={best_params[fname]})", out_img))

    fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
    for ax, (label, img) in zip(axes.ravel(), panels):
        crop = img[y0:y1, x0:x1]
        ax.imshow(crop)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("Genişlik (piksel)")
        ax.set_ylabel("Yükseklik (piksel)")
        ax.set_xticks([0, 60, 120])
        ax.set_yticks([0, 60, 120])

    fig.suptitle(f"{title} — Veri Seti: Kodak (kodim05.png, 120×120 px kesit)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    kodak_dir = base_dir / "data" / "kodak"
    results_dir = base_dir / "results"

    df_sel = pd.read_csv(results_dir / "selected_params.csv")
    df_sum = pd.read_csv(results_dir / "test_summary.csv")

    build_markdown_tables(df_sel, df_sum, results_dir / "report_tables.md")
    plot_psnr_vs_time(df_sum, results_dir / "psnr_vs_time.png")

    sample_path = kodak_dir / "kodim05.png"
    sample_bgr = cv2.imread(str(sample_path), cv2.IMREAD_COLOR)
    sample_rgb = cv2.cvtColor(sample_bgr, cv2.COLOR_BGR2RGB)

    # Gauss sigma=25 (koşul indeksi 2 -> seed 2026 + 1*100? Dikkat: run_experiment'te enumerate(..., start=1) -> cond_idx=2 için 2026+200)
    g25_params = dict(
        zip(
            df_sel[(df_sel["noise_type"] == "gaussian") & (df_sel["level"] == 25.0)]["filter"],
            df_sel[(df_sel["noise_type"] == "gaussian") & (df_sel["level"] == 25.0)]["selected_param"],
        )
    )
    rng_g = np.random.default_rng(2026 + 2 * 100)
    # kodim05 test_names[0] olduğu için rng'yi 4 ayar görüntüsü (kodim01..04) kadar ilerletelim
    for _ in range(4):
        add_gaussian_noise_rgb(sample_rgb, 25.0, rng_g)
    noisy_g25 = add_gaussian_noise_rgb(sample_rgb, 25.0, rng_g)
    make_zoom_grid(
        sample_rgb,
        noisy_g25,
        g25_params,
        "Gauss Gürültüsü (σ = 25)",
        results_dir / "zoom_gaussian_25.png",
    )

    # Tuz-biber amount=0.10 (cond_idx=5 -> seed 2026 + 5*100)
    sp10_params = dict(
        zip(
            df_sel[(df_sel["noise_type"] == "sp") & (df_sel["level"] == 0.1)]["filter"],
            df_sel[(df_sel["noise_type"] == "sp") & (df_sel["level"] == 0.1)]["selected_param"],
        )
    )
    rng_sp = np.random.default_rng(2026 + 5 * 100)
    for _ in range(4):
        add_sp_noise_rgb(sample_rgb, 0.10, rng_sp)
    noisy_sp10 = add_sp_noise_rgb(sample_rgb, 0.10, rng_sp)
    make_zoom_grid(
        sample_rgb,
        noisy_sp10,
        sp10_params,
        "Tuz-Biber Gürültüsü (d = 0.10)",
        results_dir / "zoom_sp_010.png",
    )

    print("Grafikler ve tablolar 'results/' klasörüne üretildi.")


if __name__ == "__main__":
    main()

