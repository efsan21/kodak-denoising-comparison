# Kodak Veri Seti Üzerinde Klasik Gürültü Giderme Filtrelerinin Karşılaştırılması

Bu proje, **Kodak** veri seti üzerinde dört klasik gürültü giderme filtresinin (**Gaussian**, **Median**, **Bilateral** ve **NLM**) nesnel (**PSNR**, **SSIM**), algısal (**LPIPS — AlexNet**) ve zamansal (**5 tekrarın medyan süresi, ms**) performansını karşılaştırmak için hazırlanmış tekrarlanabilir deney hattını ve IEEE formatındaki bildiri kaynağını içerir.

## Deney Metodolojisi
- **Veri Seti:** 24 görüntülük Kodak veri seti (`kodim01.png`–`kodim24.png`), ön işlemesiz özgün boyutlarında.
- **Ayar / Test Ayrımı:** `kodim01`–`kodim04` (4 görüntü) hiperparametre seçimi için; `kodim05`–`kodim24` (20 görüntü) nihai test değerlendirmesi için ayrılmıştır.
- **Gürültü Türleri ve Düzeyleri:** Bağımsız kanal Gauss gürültüsü ($\sigma \in \{10, 25, 50\}$) ve tuz-biber gürültüsü ($d \in \{0.05, 0.10, 0.20\}$), sabit rastgele tohum (`2026`) ile üretilmiştir.
- **Sayısal Güvenlik:** Aritmetik işlemlerde `float64` kullanımı ve çıktıların `[0, 255]` aralığına kırpılıp `uint8` tipine dönüştürülmesi uygulanmıştır.

## Proje Yapısı
- `run_experiment.py` — Ayar setinde parametre seçimi ve test setinde metrik/süre ölçümlerini yürüten ana betik.
- `src/denoise.py` — Gürültü ekleme, filtre adayları ve yürütme süresi ölçüm fonksiyonları.
- `src/metrics.py` — `PSNR`, `SSIM` ve AlexNet tabanlı `LPIPS` değerlendiricisi.
- `src/plots.py` — Karşılaştırma ve yakınlaştırma grafiklerini üreten modül.
- `results/` — `selected_params.csv`, `test_per_image.csv`, `test_summary.csv` ve üretilen grafikler.
- `paper/` — IEEE 2 sütunlu bildiri LaTeX kaynağı (`bildiri.tex`) ve görseller.

## Kurulum ve Çalıştırma
bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_experiment.py

