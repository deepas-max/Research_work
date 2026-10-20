# Damped-Persistence Residual Learning for Multi-Horizon PM2.5 Forecasting

Code and results for the paper **"Damped-Persistence Residual Learning: Closing the Short-Horizon Gap of Deep Multi-Horizon PM2.5 Forecasters"**.

Deep networks that forecast PM2.5 for the next 24 hours usually lose to simple persistence in the first hour.
**Damped-persistence residual (DPR)** learning fixes this. Each forecast is a damped anchor plus a learned correction:

```
y_hat[s, t+h] = mu + lambda_h * (y[s, t] - mu) + sigma * f_theta(X[s, t])_h ,   h = 1..24
```

- `lambda_h` is one learnable weight per horizon (24 parameters in total).
- It is initialised at the lag-h autocorrelation of the training series.
- DPR works with any backbone.

## Main results (KnowAir-V2, 20 stations per region, test year 2023, mean of 3 seeds)

| Backbone | BTH 1 h MAE, direct → DPR | YRD 1 h MAE, direct → DPR |
| --- | --- | --- |
| CNN | 7.40 → 5.51 (−25.6%) | 4.91 → 3.81 (−22.3%) |
| GRU | 6.43 → 5.56 (−13.6%) | 4.45 → 3.87 (−13.1%) |
| Transformer | 6.54 → 5.68 (−13.3%) | 4.42 → 3.88 (−12.1%) |
| CNN-BiLSTM-Att | 6.88 → 5.50 (−20.0%) | 4.90 → 3.83 (−21.9%) |

- Each 1-hour gain holds at all 20 stations of the region (Wilcoxon p < 0.001). Persistence scores 5.64 (BTH) and 3.85 (YRD).
- The change in the 1–24 h mean error is small: between −2.3% and +2.0%.
- Full tables are in `results/<region>/summary.csv`. Station-level tests are in `wilcoxon_tests.csv`.

## Repository layout

```
dpr_pm25.py                      complete pipeline: download, features, 34 model configurations x 3 seeds, metrics, tests, figures
notebooks/DPR_PM25_KnowAirV2.ipynb   the same pipeline as a Google Colab notebook
scripts/make_paper_figures.py    draws Figs. 1-5 of the paper from the result tables
results/bth/, results/yrd/       result tables and pipeline figures of the runs reported in the paper
requirements.txt, LICENSE, CITATION.cff
```

## How to run

**Google Colab (recommended).**
1. Open `notebooks/DPR_PM25_KnowAirV2.ipynb` and select a T4 GPU.
2. Set `REGION` in step 1 and choose **Run all**. A full region takes about 1–1.5 hours.
3. Progress is saved in Google Drive, so after a disconnect, **Run all** resumes where it stopped.

**Locally.**
```bash
pip install -r requirements.txt
AQ_REGION=yrd   python dpr_pm25.py          # Yangtze River Delta  -> ./results_yrd/
AQ_REGION=bthsa python dpr_pm25.py          # Beijing-Tianjin-Hebei -> ./results_bthsa/
AQ_REGION=bthsa AQ_ONLY_BASELINES=1 python dpr_pm25.py   # NLinear and DLinear only (CPU is fine)
AQ_QUICK_TEST=1 python dpr_pm25.py          # short smoke test with tiny settings
```
The dataset is downloaded from Zenodo and checked by MD5: 640 MB for BTH and 357 MB for YRD.

**Paper figures.**
```bash
python scripts/make_paper_figures.py        # writes ./paper_figures/*.png and *.pdf
```

## Settings

| Setting | Value |
| --- | --- |
| Input window | 72 h |
| Forecast horizon | 24 h, all hours predicted at once |
| Inputs | 14: PM2.5, O3, t2m, d2m, sp, tp, blh, msdwswrf, u100, v100, hour and day-of-year terms |
| Data split | train 2019–2021, validation 2022, test 2023 |
| Training | AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, at most 12 epochs, early stopping with patience 3 on validation MAE, batch 512, seeds 0/1/2 |

## Notes on the reported runs

- **YRD:** produced by `dpr_pm25.py` as published here.
- **BTH:** produced by the previous version of the same code. It is identical except that it did not yet include the NLinear/DLinear baselines, so the BTH folder has no rows for them. They can be added with `AQ_ONLY_BASELINES=1`.
- **Hardware:** both regions ran on an NVIDIA T4 GPU (PyTorch 2.11, Python 3.13).
- **Omitted file:** `example_forecasts_station0.csv` (7 MB per region) is left out of the repository. The pipeline regenerates it.

## Data

KnowAir-V2: Wang S. et al. (2025), *PCDCNet*, arXiv:2505.19842. Data: https://doi.org/10.5281/zenodo.15614907 (CC BY 4.0).

## Citation

See `CITATION.cff`. Please also cite the KnowAir-V2 dataset.

## License

MIT (code). The result tables are released under CC BY 4.0.
