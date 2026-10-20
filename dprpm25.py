# %% [markdown]
# # Damped-persistence residual (DPR) learning for multi-horizon PM2.5 forecasting (KnowAir-V2)
# ### Five backbones x four output formulations x three seeds, NLinear/DLinear baselines, sweeps, ablations, Wilcoxon tests
#
# **How to run in Google Colab**
# 1. Menu: **Runtime -> Change runtime type -> T4 GPU -> Save**.
# 2. Choose the region in step 1 below (`"yrd"` or `"bthsa"`), then **Runtime -> Run all**. Click **Allow** for Google Drive.
# 3. At the end `results_<region>.zip` is saved in Google Drive (folder `aq_project`) and downloaded.
#
# The dataset, every finished run and the results are kept in Drive, so after a disconnect **Run all** resumes where it stopped.
# A full region takes about 1 to 1.5 hours on a T4 GPU. Set `ONLY_BASELINES = True` to train only NLinear and DLinear (CPU is fine).
#
# **Run locally:** `AQ_REGION=yrd python dpr_pm25.py` (results go to `./results_yrd`).

# %%
# ===== 1. SETTINGS (normally nothing needs changing) =====
import os, sys, json, time, math, random, hashlib, zipfile, subprocess, platform, pickle, urllib.request, warnings
from pathlib import Path

QUICK_TEST = os.environ.get("AQ_QUICK_TEST") == "1"     # set AQ_QUICK_TEST=1 for a fast smoke test with tiny settings

REGION       = os.environ.get("AQ_REGION", "yrd")   # "yrd" (Yangtze River Delta, 127 stations) or "bthsa" (Beijing-Tianjin-Hebei, 228)
N_STATIONS   = 4 if QUICK_TEST else 20      # stations used, spread evenly over the station list
TRAIN_YEARS  = ("2019-01-01", "2021-12-31")
VAL_YEARS    = ("2022-01-01", "2022-12-31")
TEST_YEARS   = ("2023-01-01", "2023-12-31")
LOOKBACK     = 72                 # hours of history given to the model
HORIZON      = 24                 # hours predicted ahead (all 24 at once)
REPORT_H     = [1, 6, 12, 24]     # horizons highlighted in tables
SEEDS        = [0, 1] if QUICK_TEST else [0, 1, 2]
EPOCHS       = 1 if QUICK_TEST else 12
PATIENCE     = 3                  # early stopping on validation MAE
BATCH_SIZE   = 512
LR           = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN       = 64
DROPOUT      = 0.1
TRAIN_STRIDE = 48 if QUICK_TEST else 2      # use every n-th hour as a training forecast origin
EVAL_STRIDE  = 24 if QUICK_TEST else 1
PM_BINS      = [0, 35, 75, 115, 150, 1e9]   # PM2.5 level bands (ug/m3) for the error-by-pollution-level analysis
EXCEED       = [75, 150]          # thresholds (ug/m3) for the exceedance-warning scores
K_NEIGH      = 4                  # number of nearest neighbouring stations whose PM2.5 history is added as input
K_SWEEP      = [2, 8]             # other neighbour counts tried on one backbone
ALPHA_SWEEP  = [0.5, 1.0, 2.0]    # episode-weighted loss, tried on one backbone: w = 1 + alpha * min(y, W_CAP) / W_REF
W_REF, W_CAP = 75.0, 300.0
ONLY_BASELINES = os.environ.get("AQ_ONLY_BASELINES") == "1"   # True: train only NLinear and DLinear
SAVE_TO_DRIVE = True              # in Colab: keep data, finished runs and results in Google Drive (ignored outside Colab)

# %%
# ===== 2. LIBRARIES =====
def ensure(pkg, import_name=None):
    try:
        __import__(import_name or pkg)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

ensure("xarray"); ensure("netCDF4"); ensure("h5netcdf")

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")
IN_COLAB = "google.colab" in sys.modules
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

BASE_DIR = Path(os.environ.get("AQ_WORK_DIR", Path.cwd()))
if SAVE_TO_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")                                # a pop-up asks you to allow access: click Allow
    BASE_DIR = Path("/content/drive/MyDrive/aq_project")         # everything lives here and survives a Colab reset
BASE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = BASE_DIR / (f"results_{REGION}_baselines" if ONLY_BASELINES else f"results_{REGION}")
print("Region:", REGION, "| results folder:", RESULTS_DIR)
print("Working folder:", BASE_DIR)
CACHE_DIR = RESULTS_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

GPU_NAME = torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none (CPU)"
print("Device:", DEVICE, "|", GPU_NAME, "| torch", torch.__version__, "| xarray", xr.__version__)
if DEVICE.type != "cuda" and not QUICK_TEST:
    print("\n*** WARNING: no GPU found. Choose Runtime > Change runtime type > T4 GPU, then Run all again. ***")

# %%
# ===== 3. DOWNLOAD KnowAir-V2 (Zenodo record 15614907; 640 MB for bthsa, 357 MB for yrd) =====
ZENODO = "https://zenodo.org/records/15614907/files/{}?download=1"
MD5 = {"dataset_bthsa.nc": "7c738d99246683c2711ac48f3a737aa9", "dataset_yrd.nc": "7c7dcef8b5070cbff3ec9abc198a0fb9"}

def md5sum(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()

def download(name, tries=15):
    """Resumable download: if the connection breaks, it continues from where it stopped (up to 15 tries)."""
    dest = BASE_DIR / name
    url = ZENODO.format(name)
    for attempt in range(1, tries + 1):
        if dest.exists() and (name not in MD5 or md5sum(dest) == MD5[name]):
            print(f"{name}: complete and verified ({dest.stat().st_size / 1e6:.0f} MB)")
            return dest
        print(f"Downloading {name} (attempt {attempt}) ...")
        subprocess.run(["wget", "-c", "-q", "--show-progress", "--progress=dot:giga", "--tries=3",
                        "--timeout=60", "-O", str(dest), url])
        if dest.exists() and name in MD5 and md5sum(dest) != MD5[name]:
            size = dest.stat().st_size / 1e6
            print(f"  got {size:.0f} MB so far, continuing ...")
            if size > 700: dest.unlink()          # corrupt beyond the real size: start again
    raise RuntimeError(f"Could not download {name} after {tries} tries. Wait a while and press Run all again.")

nc_path = os.environ.get("AQ_FILE")
DATA_SOURCE = "local file"
if nc_path is None:
    nc_path = download(f"dataset_{REGION}.nc")
    DATA_SOURCE = "Zenodo record 15614907 (md5 verified)"
try:
    stations_csv = pd.read_csv(os.environ.get("AQ_STATIONS") or download(f"stations_{REGION}.csv", tries=2))
except Exception as e:
    stations_csv = None; print("Station coordinate file not available:", e)
print("Data file:", nc_path)

# %%
# ===== 4. READ THE DATA AND SELECT STATIONS AND YEARS =====
ds = xr.open_dataset(nc_path)
print(ds)                                    # full description of the file, useful if anything below fails

def find_dim(keys):
    for d in ds.dims:
        if any(k in str(d).lower() for k in keys):
            return d
    raise ValueError(f"No dimension matching {keys} in {list(ds.dims)}")

S_DIM, T_DIM = find_dim(["station", "node", "site"]), find_dim(["time", "date"])

# every variable that has exactly the (station, time) shape is used as an input feature
if len(ds.data_vars) == 1 and len(next(iter(ds.data_vars.values())).dims) == 3:      # one 3-D array with a feature axis
    arr = next(iter(ds.data_vars.values()))
    f_dim = [d for d in arr.dims if d not in (S_DIM, T_DIM)][0]
    labels = [str(v) for v in (arr[f_dim].values if f_dim in arr.coords else range(arr.sizes[f_dim]))]
    ds = xr.Dataset({lab: arr.isel({f_dim: i}, drop=True) for i, lab in enumerate(labels)})
VARS = [v for v in ds.data_vars if set(ds[v].dims) == {S_DIM, T_DIM} and np.issubdtype(ds[v].dtype, np.number)]
norm = lambda s: "".join(ch for ch in str(s).lower() if ch.isalnum())
pm_matches = [v for v in VARS if norm(v) in ("pm25", "pm2p5") or norm(v).startswith("pm25")]
assert pm_matches, f"Could not find the PM2.5 variable among {VARS}"
TARGET = pm_matches[0]
VARS = [TARGET] + [v for v in VARS if v != TARGET]                 # PM2.5 first

times = pd.DatetimeIndex(pd.to_datetime(ds[T_DIM].values)) if np.issubdtype(ds[T_DIM].dtype, np.datetime64) \
    else pd.date_range("2016-01-01", periods=ds.sizes[T_DIM], freq="h")
step_hours = pd.Series(times).diff().dropna().dt.total_seconds().div(3600)
assert (step_hours == 1).all(), "The time axis is not strictly hourly"

n_all = ds.sizes[S_DIM]
st_idx = np.unique(np.linspace(0, n_all - 1, min(N_STATIONS, n_all)).round().astype(int))
t_mask = (times >= TRAIN_YEARS[0]) & (times <= pd.Timestamp(TEST_YEARS[1]) + pd.Timedelta(hours=23))
t_idx = np.where(t_mask)[0]
sub = ds[VARS].isel({S_DIM: st_idx, T_DIM: slice(t_idx[0], t_idx[-1] + 1)}).transpose(S_DIM, T_DIM).load()
times = times[t_idx[0]: t_idx[-1] + 1]
raw = np.stack([sub[v].values.astype(np.float32) for v in VARS], axis=-1)          # (stations, hours, variables)
station_ids = [str(x) for x in (sub[S_DIM].values if S_DIM in sub.coords else st_idx)]
S, T, V = raw.shape
print(f"\nUsing {S} of {n_all} stations, {T} hours from {times[0]} to {times[-1]}, {V} variables: {VARS}")

# data quality report
quality = pd.DataFrame({"variable": VARS, "missing_pct": [100 * np.isnan(raw[..., i]).mean() for i in range(V)],
                        "min": np.nanmin(raw, axis=(0, 1)), "mean": np.nanmean(raw, axis=(0, 1)),
                        "max": np.nanmax(raw, axis=(0, 1))})
quality.to_csv(RESULTS_DIR / "data_quality.csv", index=False)
print(quality.to_string(index=False))
st_table = pd.DataFrame({"station_index": st_idx, "station_id": station_ids,
                         "pm25_mean": np.nanmean(raw[..., 0], axis=1)})
if stations_csv is not None and len(stations_csv) == n_all:
    for c in stations_csv.columns:
        st_table[f"meta_{c}"] = stations_csv.iloc[st_idx][c].values
st_table.to_csv(RESULTS_DIR / "stations_used.csv", index=False)

# PM2.5 of every station in the file (the neighbours of the selected stations are taken from here)
pm_all = ds[TARGET].isel({T_DIM: slice(t_idx[0], t_idx[-1] + 1)}).transpose(S_DIM, T_DIM).load().values.astype(np.float32)

def station_coordinates():
    def pick(names, table):
        for c in table:
            if norm(c) in names: return c
    if stations_csv is not None and len(stations_csv) == n_all:
        lo, la = pick(("lon", "longitude", "lng"), stations_csv.columns), pick(("lat", "latitude"), stations_csv.columns)
        if lo and la: return stations_csv[lo].values.astype(float), stations_csv[la].values.astype(float)
    lo, la = pick(("lon", "longitude", "lng"), ds.variables), pick(("lat", "latitude"), ds.variables)
    if lo and la:
        return np.asarray(ds[lo].values, float), np.asarray(ds[la].values, float)
    if ONLY_BASELINES:     # NLinear/DLinear use only the station's own PM2.5, so coordinates are not needed
        print("Station coordinates not found; not needed for the baseline-only run (neighbour features are placeholders).")
        return np.arange(n_all, dtype=float), np.zeros(n_all)
    raise RuntimeError("Station coordinates not found (needed to choose neighbouring stations). "
                       "Run the cell again (the stations file download may have failed) or set AQ_STATIONS to a CSV with lon/lat.")
LON, LAT = station_coordinates()

K_MAX = min(max([K_NEIGH] + K_SWEEP), n_all - 1)
R_EARTH = 6371.0
neigh_idx = np.zeros((S, K_MAX), int); neigh_km = np.zeros((S, K_MAX)); neigh_rel = np.zeros((S, K_MAX, 2), np.float32)
for i, s_ in enumerate(st_idx):
    east  = np.radians(LON - LON[s_]) * np.cos(np.radians(LAT[s_])) * R_EARTH        # km to the east of the station
    north = np.radians(LAT - LAT[s_]) * R_EARTH                                      # km to the north
    dist = np.hypot(east, north); dist[s_] = np.inf
    order = np.argsort(dist, kind="stable")[:K_MAX]
    neigh_idx[i], neigh_km[i] = order, dist[order]
    neigh_rel[i] = np.stack([east[order], north[order]], axis=1) / 100.0             # in units of 100 km
pd.DataFrame([{"station_index": int(st_idx[i]), "station_id": station_ids[i], "rank": k + 1, "neighbour_index": int(neigh_idx[i, k]),
               "distance_km": neigh_km[i, k], "east_km": 100 * neigh_rel[i, k, 0], "north_km": 100 * neigh_rel[i, k, 1]}
              for i in range(S) for k in range(K_MAX)]).to_csv(RESULTS_DIR / "neighbours.csv", index=False)
print(f"Nearest-neighbour distance: median {np.median(neigh_km[:, 0]):.1f} km; "
      f"distance to neighbour {min(K_NEIGH, K_MAX)}: median {np.median(neigh_km[:, min(K_NEIGH, K_MAX) - 1]):.1f} km")

# %%
# ===== 5. SPLITS, SCALING (training period only) AND FORECAST WINDOWS =====
def span(period):
    a = int(np.searchsorted(times, pd.Timestamp(period[0])))
    b = int(np.searchsorted(times, pd.Timestamp(period[1]) + pd.Timedelta(hours=24)))
    return a, b                                                  # [a, b) in hour index
SPANS = {"train": span(TRAIN_YEARS), "val": span(VAL_YEARS), "test": span(TEST_YEARS)}

a, b = SPANS["train"]
mu = np.nanmean(raw[:, a:b], axis=(0, 1)); sd = np.nanstd(raw[:, a:b], axis=(0, 1)) + 1e-6
scaled = (raw - mu) / sd
hod, doy = times.hour.values, times.dayofyear.values
calendar = np.stack([np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                     np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], axis=-1).astype(np.float32)
local = np.concatenate([scaled, np.broadcast_to(calendar, (S, T, 4))], axis=-1)          # (S, T, V + 4)
neigh_pm = np.nan_to_num((pm_all[neigh_idx] - mu[0]) / sd[0]).transpose(0, 2, 1)         # (S, T, K_MAX) past PM2.5 of neighbours
neigh_pos = np.broadcast_to(neigh_rel.reshape(S, 1, 2 * K_MAX), (S, T, 2 * K_MAX))       # where each neighbour lies (constant)
features = np.concatenate([local, neigh_pm, neigh_pos], axis=-1).astype(np.float32)
FEATURE_NAMES = VARS + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"] + [f"nb{k + 1}_pm25" for k in range(K_MAX)] \
    + [f"nb{k + 1}_{d}" for k in range(K_MAX) for d in ("east", "north")]
N_LOCAL = V + 4
F_ALL = features.shape[-1]
LOCAL_IDX = list(range(N_LOCAL))                                # the station's own variables + calendar
UNIVARIATE_IDX = [0] + list(range(V, N_LOCAL))                  # PM2.5 history + calendar only
def with_neighbours(base, k):                                   # add the k nearest neighbours' PM2.5 and positions
    k = min(k, K_MAX)
    return list(base) + [N_LOCAL + j for j in range(k)] + [N_LOCAL + K_MAX + 2 * j + d for j in range(k) for d in (0, 1)]

bad = np.isnan(local).any(-1)                                    # hours with any missing local input
bad_cum = np.concatenate([np.zeros((S, 1), np.int64), np.cumsum(bad, axis=1)], axis=1)

def make_origins(split, stride):
    """Forecast origins t: inputs are hours t-LOOKBACK+1..t, targets are t+1..t+HORIZON, all inside the split."""
    a, b = SPANS[split]
    t = np.arange(a + LOOKBACK - 1, b - HORIZON, stride)
    out_s, out_t = [], []
    for s in range(S):
        clean = (bad_cum[s, t + HORIZON + 1] - bad_cum[s, t - LOOKBACK + 1]) == 0
        out_s.append(np.full(clean.sum(), s)); out_t.append(t[clean])
    return np.concatenate(out_s), np.concatenate(out_t)

ORIGINS = {"train": make_origins("train", TRAIN_STRIDE), "val": make_origins("val", EVAL_STRIDE),
           "test": make_origins("test", EVAL_STRIDE)}
for k, (os_, ot_) in ORIGINS.items():
    print(f"{k:5s}: {len(os_):7d} forecast windows, {times[SPANS[k][0]]} to {times[SPANS[k][1] - 1]}")

X_ALL  = torch.tensor(np.nan_to_num(features), device=DEVICE)                   # (S, T, F)
PM_RAW = torch.tensor(np.nan_to_num(raw[..., 0]), device=DEVICE)                # (S, T), ug/m3
PM_MU, PM_SD = float(mu[0]), float(sd[0])
IN_OFF  = torch.arange(-LOOKBACK + 1, 1, device=DEVICE)
OUT_OFF = torch.arange(1, HORIZON + 1, device=DEVICE)

def batch(s_idx, t_idx):
    s, t = s_idx[:, None], t_idx[:, None]
    return X_ALL[s, t + IN_OFF], PM_RAW[s, t + OUT_OFF]         # inputs (B, L, F), targets in ug/m3 (B, H)

# %%
# ===== 6. MODELS =====
class HybridNet(nn.Module):
    """CNN -> (Bi)LSTM -> attention pooling -> linear head. The three flags give the ablation variants."""
    def __init__(self, n_in, use_cnn=True, bidirectional=True, use_attention=True):
        super().__init__()
        self.use_cnn, self.use_attention = use_cnn, use_attention
        if use_cnn:
            self.cnn = nn.Sequential(nn.Conv1d(n_in, HIDDEN, 3, padding=1), nn.ReLU(),
                                     nn.Conv1d(HIDDEN, HIDDEN, 3, padding=1), nn.ReLU(), nn.Dropout(DROPOUT))
        self.rnn = nn.LSTM(HIDDEN if use_cnn else n_in, HIDDEN, batch_first=True, bidirectional=bidirectional)
        d = HIDDEN * (2 if bidirectional else 1)
        if use_attention:
            self.att = nn.Sequential(nn.Linear(d, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 1))
        self.head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(d * (2 if use_attention else 1), HORIZON))
        self.last_attention = None
    def forward(self, x):
        if self.use_cnn:
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.rnn(x)                                       # (B, L, d)
        last = h[:, -1]
        if self.use_attention:
            w = torch.softmax(self.att(h).squeeze(-1), dim=1)    # (B, L) weights over the past hours
            self.last_attention = w.detach()
            last = torch.cat([(w.unsqueeze(-1) * h).sum(1), last], dim=1)
        return self.head(last)

class RNNNet(nn.Module):
    def __init__(self, n_in, cell):
        super().__init__()
        self.rnn = getattr(nn, cell)(n_in, HIDDEN, num_layers=2, batch_first=True, dropout=DROPOUT)
        self.head = nn.Linear(HIDDEN, HORIZON)
    def forward(self, x):
        return self.head(self.rnn(x)[0][:, -1])

class CNNNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        layers, c = [], n_in
        for dilation in (1, 2, 4, 8):
            layers += [nn.Conv1d(c, HIDDEN, 3, padding=dilation, dilation=dilation), nn.ReLU()]; c = HIDDEN
        self.cnn = nn.Sequential(*layers, nn.Dropout(DROPOUT))
        self.head = nn.Linear(2 * HIDDEN, HORIZON)
    def forward(self, x):
        h = self.cnn(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h[..., -1]], dim=1))

class TransformerNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.proj = nn.Linear(n_in, HIDDEN)
        self.pos = nn.Parameter(torch.zeros(1, LOOKBACK, HIDDEN)); nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(HIDDEN, 4, 2 * HIDDEN, DROPOUT, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(2 * HIDDEN, HORIZON)
    def forward(self, x):
        h = self.enc(self.proj(x) + self.pos)
        return self.head(torch.cat([h.mean(1), h[:, -1]], dim=1))

class LinearNet(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.fc = nn.Linear(n_in * LOOKBACK, HORIZON)
    def forward(self, x):
        return self.fc(x.flatten(1))

class NLinearNet(nn.Module):
    """NLinear (Zeng et al., 2023): subtract the last value, one linear layer over time, add the last value back.
    Applied to the PM2.5 history only (channel-independent), as in the original."""
    def __init__(self, n_in):
        super().__init__()
        self.fc = nn.Linear(LOOKBACK, HORIZON)
    def forward(self, x):
        p = x[..., 0]; last = p[:, -1:]
        return self.fc(p - last) + last

class DLinearNet(nn.Module):
    """DLinear (Zeng et al., 2023): split the history into a moving-average trend and a remainder,
    one linear layer for each, summed. PM2.5 history only (channel-independent), kernel 25 as in the original."""
    def __init__(self, n_in, kernel=25):
        super().__init__()
        self.kernel = kernel
        self.fc_trend, self.fc_rest = nn.Linear(LOOKBACK, HORIZON), nn.Linear(LOOKBACK, HORIZON)
    def forward(self, x):
        p = x[..., 0]
        pad = (self.kernel - 1) // 2
        padded = torch.cat([p[:, :1].expand(-1, pad), p, p[:, -1:].expand(-1, self.kernel - 1 - pad)], dim=1)
        trend = padded.unfold(1, self.kernel, 1).mean(-1)
        return self.fc_trend(trend) + self.fc_rest(p - trend)

BACKBONES = {
    "Linear":         lambda n: LinearNet(n),
    "CNN":            lambda n: CNNNet(n),
    "GRU":            lambda n: RNNNet(n, "GRU"),
    "Transformer":    lambda n: TransformerNet(n),
    "CNN-BiLSTM-Att": lambda n: HybridNet(n),
}
if os.environ.get("AQ_BACKBONES"):                               # optional: run only the listed backbones
    BACKBONES = {k: v for k, v in BACKBONES.items() if k in os.environ["AQ_BACKBONES"].split(",")}
if ONLY_BASELINES:
    BACKBONES = {}
HYBRID = "CNN-BiLSTM-Att"
FOCUS = "GRU" if "GRU" in BACKBONES else (list(BACKBONES)[0] if BACKBONES else "none")      # backbone used for the detailed figures and the sweeps

# Damped persistence: the best linear forecast from the last value alone, y(t+h) = mu + lam_h * (y(t) - mu),
# where lam_h is the autocorrelation of PM2.5 at lag h, estimated on the training period.
a, b = SPANS["train"]
pm_std = (raw[:, a:b, 0] - PM_MU) / PM_SD
LAM0 = np.array([np.nanmean(pm_std[:, :-h] * pm_std[:, h:]) / np.nanmean(pm_std ** 2) for h in range(1, HORIZON + 1)]).clip(0, 1)
print("Training-period autocorrelation of PM2.5 at 1, 6, 12, 24 h:", np.round(LAM0[[h - 1 for h in REPORT_H]], 3))

class Forecaster(nn.Module):
    """A backbone plus an output formulation.
       direct  : y_hat = mu + sd * f(x)                               (the usual setup)
       residual: y_hat = y_last + sd * f(x)                           (correction to plain persistence)
       damped  : y_hat = mu + lam_h * (y_last - mu) + sd * f(x)       (correction to damped persistence; lam_h is learned
                 per horizon, starting from the training autocorrelation)"""
    def __init__(self, net, feat, mode):
        super().__init__()
        self.net, self.mode = net, mode
        self.register_buffer("idx", torch.tensor(feat))
        if mode == "damped":
            self.lam = nn.Parameter(torch.tensor(LAM0, dtype=torch.float32))
        elif mode == "damped_fixed":
            self.register_buffer("lam", torch.tensor(LAM0, dtype=torch.float32))
    def forward(self, x, last):
        out = self.net(x[..., self.idx]) * PM_SD
        if self.mode == "direct":
            return PM_MU + out
        lam = 1.0 if self.mode == "residual" else self.lam
        return PM_MU + lam * (last[:, None] - PM_MU) + out

# The four formulations compared on every backbone (two factors, each switched on and off)
#   Direct        : the network outputs PM2.5 itself from the station's own history (the usual setup)
#   DPR           : damped-persistence residual, the network corrects a damped-persistence forecast
#   Direct + NB   : direct output, with the PM2.5 history of the K nearest stations added as input
#   DPR + NB      : both together (the proposed formulation)
NB_IDX = with_neighbours(LOCAL_IDX, K_NEIGH)
VARIANTS = {"Direct": ("direct", LOCAL_IDX), "DPR": ("damped", LOCAL_IDX),
            "Direct + NB": ("direct", NB_IDX), "DPR + NB": ("damped", NB_IDX)}
BASELINE_VARIANT, PROPOSED_VARIANT = "Direct", "DPR + NB"

SPECS = {}
def add(name, backbone, variant, group, mode, feat, alpha=0.0, k=0, build=None):
    SPECS[name] = dict(backbone=backbone, variant=variant, group=group, mode=mode, alpha=alpha, k=k, feat=feat,
                       build=build or BACKBONES[backbone])
for b in BACKBONES:
    for v, (mode, feat) in VARIANTS.items():
        add(f"{b} | {v}", b, v, "main", mode, feat, k=K_NEIGH if "NB" in v else 0)
EXTRAS = os.environ.get("AQ_MAIN_ONLY") != "1" and not ONLY_BASELINES                    # AQ_MAIN_ONLY=1 skips the sweeps and ablations
for k_ in (K_SWEEP if EXTRAS else []):
    if k_ <= K_MAX:
        add(f"{FOCUS} | DPR + NB (K={k_})", FOCUS, f"K={k_}", "k_sweep", "damped", with_neighbours(LOCAL_IDX, k_), k=k_)
for a_ in (ALPHA_SWEEP if EXTRAS else []):
    add(f"{FOCUS} | DPR + NB, EW (alpha={a_:g})", FOCUS, f"alpha={a_:g}", "alpha_sweep", "damped", NB_IDX, alpha=a_, k=K_NEIGH)
if EXTRAS:
    add(f"{FOCUS} | Direct, w/o exogenous", FOCUS, "Direct, w/o exogenous", "inputs", "direct", UNIVARIATE_IDX)
    add(f"{FOCUS} | DPR + NB, w/o exogenous", FOCUS, "DPR + NB, w/o exogenous", "inputs", "damped",
        with_neighbours(UNIVARIATE_IDX, K_NEIGH), k=K_NEIGH)
    add(f"{FOCUS} | Residual (plain persistence anchor)", FOCUS, "Residual (lam = 1)", "anchor", "residual", LOCAL_IDX)
    add(f"{FOCUS} | DPR (anchor fixed, not learned)", FOCUS, "DPR (lam fixed)", "anchor", "damped_fixed", LOCAL_IDX)
if HYBRID in BACKBONES and EXTRAS:
    add(f"{HYBRID} | Direct, w/o CNN", HYBRID, "w/o CNN", "ablation", "direct", LOCAL_IDX, build=lambda n: HybridNet(n, use_cnn=False))
    add(f"{HYBRID} | Direct, w/o bidirection", HYBRID, "w/o bidirection", "ablation", "direct", LOCAL_IDX, build=lambda n: HybridNet(n, bidirectional=False))
    add(f"{HYBRID} | Direct, w/o attention", HYBRID, "w/o attention", "ablation", "direct", LOCAL_IDX, build=lambda n: HybridNet(n, use_attention=False))
# Recent strong linear baselines (Zeng et al., 2023), trained exactly like every other model
SOTA = {"NLinear": lambda n: NLinearNet(n), "DLinear": lambda n: DLinearNet(n)}
for b_, build_ in SOTA.items():
    add(f"{b_} | Direct", b_, "Direct", "sota_baseline", "direct", [0], build=build_)
print(len(SPECS), "configurations x", len(SEEDS), "seeds =", len(SPECS) * len(SEEDS), "training runs")

# %%
# ===== 7. TRAINING AND EVALUATION =====
NB = len(PM_BINS) - 1
BIN_EDGES = torch.tensor(PM_BINS[1:-1], device=DEVICE, dtype=torch.float32)
THRESH = torch.tensor(EXCEED, device=DEVICE, dtype=torch.float32)
f64 = dict(device=DEVICE, dtype=torch.float64)
H_RANGE = torch.arange(HORIZON, device=DEVICE)

class ErrorStats:
    """Accumulates errors per station x horizon, per pollution band x horizon (band of the observed target, and band of
    the last value known at forecast time), per station x band, and exceedance-warning counts."""
    def __init__(self):
        z = lambda *shape: torch.zeros(*shape, **f64)
        self.abs, self.sq, self.n = z(S, HORIZON), z(S, HORIZON), z(S, HORIZON)
        self.y, self.y2 = z(HORIZON), z(HORIZON)
        self.b_abs, self.b_err, self.b_n = z(NB * HORIZON), z(NB * HORIZON), z(NB * HORIZON)      # by observed level
        self.o_abs, self.o_n = z(NB * HORIZON), z(NB * HORIZON)                                   # by level at forecast time
        self.sb_abs, self.sb_n = z(S * NB), z(S * NB)
        self.tp, self.fp, self.fn = z(len(EXCEED), HORIZON), z(len(EXCEED), HORIZON), z(len(EXCEED), HORIZON)
    def add(self, s_idx, pred, y, last):
        e = (pred - y).double(); ae = e.abs(); one = torch.ones_like(e)
        self.abs.index_add_(0, s_idx, ae); self.sq.index_add_(0, s_idx, e ** 2); self.n.index_add_(0, s_idx, one)
        self.y += y.double().sum(0); self.y2 += (y.double() ** 2).sum(0)
        band = torch.bucketize(y, BIN_EDGES)                                                      # (B, H)
        bh = (band * HORIZON + H_RANGE).flatten()
        self.b_abs.index_add_(0, bh, ae.flatten()); self.b_err.index_add_(0, bh, e.flatten()); self.b_n.index_add_(0, bh, one.flatten())
        oh = (torch.bucketize(last, BIN_EDGES)[:, None] * HORIZON + H_RANGE).flatten()
        self.o_abs.index_add_(0, oh, ae.flatten()); self.o_n.index_add_(0, oh, one.flatten())
        sb = (s_idx[:, None] * NB + band).flatten()
        self.sb_abs.index_add_(0, sb, ae.flatten()); self.sb_n.index_add_(0, sb, one.flatten())
        for k in range(len(EXCEED)):
            o, p = y > THRESH[k], pred > THRESH[k]
            self.tp[k] += (o & p).double().sum(0); self.fp[k] += (~o & p).double().sum(0); self.fn[k] += (o & ~p).double().sum(0)
    def result(self):
        n_h = self.n.sum(0); sst = self.y2 - self.y ** 2 / n_h
        v = lambda t: t.view(NB, HORIZON)
        nan = lambda num, den: torch.where(den > 0, num / den.clamp(min=1), torch.full_like(num, float("nan"))).cpu().numpy()
        return {"mae_h": (self.abs.sum(0) / n_h).cpu().numpy(), "rmse_h": (self.sq.sum(0) / n_h).sqrt().cpu().numpy(),
                "r2_h": (1 - self.sq.sum(0) / sst).cpu().numpy(), "station_mae_h": nan(self.abs, self.n),
                "station_band_mae": nan(self.sb_abs.view(S, NB), self.sb_n.view(S, NB)),
                "band_mae": nan(v(self.b_abs).sum(1), v(self.b_n).sum(1)), "band_bias": nan(v(self.b_err).sum(1), v(self.b_n).sum(1)),
                "band_n": v(self.b_n).sum(1).cpu().numpy(), "band_mae_h": nan(v(self.b_abs), v(self.b_n)),
                "oband_mae": nan(v(self.o_abs).sum(1), v(self.o_n).sum(1)), "oband_n": v(self.o_n).sum(1).cpu().numpy(),
                "oband_mae_h": nan(v(self.o_abs), v(self.o_n)),
                "tp": self.tp.cpu().numpy(), "fp": self.fp.cpu().numpy(), "fn": self.fn.cpu().numpy()}

@torch.no_grad()
def evaluate(fn, split, collect_station0=False, attention_model=None):
    s_all, t_all = (torch.tensor(a, device=DEVICE) for a in ORIGINS[split])
    stats, st0, att_sum, att_n = ErrorStats(), [], None, 0
    for i in range(0, len(s_all), 4096):
        s_idx, t_idx = s_all[i:i + 4096], t_all[i:i + 4096]
        x, y = batch(s_idx, t_idx)
        pred = fn(x, s_idx, t_idx).clamp(min=0)                                   # concentrations cannot be negative
        stats.add(s_idx, pred, y, PM_RAW[s_idx, t_idx])
        if collect_station0 and (s_idx == 0).any():
            st0.append(pred[s_idx == 0][:, [h - 1 for h in REPORT_H]].cpu().numpy())
        if attention_model is not None and attention_model.last_attention is not None:
            a = attention_model.last_attention.sum(0).double()
            att_sum = a if att_sum is None else att_sum + a; att_n += len(s_idx)
    out = stats.result()
    if collect_station0: out["station0_pred"] = np.concatenate(st0) if st0 else np.zeros((0, len(REPORT_H)))
    if att_sum is not None: out["attention"] = (att_sum / att_n).cpu().numpy()
    return out

def latency_ms(model):
    model.eval()
    x = torch.randn(1, LOOKBACK, F_ALL, device=DEVICE); last = torch.zeros(1, device=DEVICE); times_ = []
    with torch.no_grad():
        for i in range(60):
            if DEVICE.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); model(x, last)
            if DEVICE.type == "cuda": torch.cuda.synchronize()
            if i >= 10: times_.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times_))

KEYS = ["name", "backbone", "variant", "group", "mode", "alpha", "k", "seed"]

def run(name, seed):
    safe = "".join(ch if ch.isalnum() else "_" for ch in name)
    cache = CACHE_DIR / f"{safe}_seed{seed}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    spec = SPECS[name]
    set_seed(seed)
    model = Forecaster(spec["build"](len(spec["feat"])), spec["feat"], spec["mode"]).to(DEVICE)
    fn = lambda x, s, t: model(x, PM_RAW[s, t])                                     # forecast in ug/m3
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    s_tr, t_tr = (torch.tensor(a, device=DEVICE) for a in ORIGINS["train"])
    gen = torch.Generator(device=DEVICE); gen.manual_seed(seed)

    history, best, best_state, wait, t0 = [], float("inf"), None, 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(s_tr), device=DEVICE, generator=gen); total = 0.0
        for i in range(0, len(perm), BATCH_SIZE):
            j = perm[i:i + BATCH_SIZE]
            x, y = batch(s_tr[j], t_tr[j])
            err = (fn(x, s_tr[j], t_tr[j]) - y) / PM_SD                           # standardized error, same scale for every variant
            w = 1.0 + spec["alpha"] * y.clamp(max=W_CAP) / W_REF                  # alpha = 0 gives the ordinary MSE
            loss = (w * err ** 2).mean() / w.mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total += loss.item() * len(j)
        sched.step(); model.eval()
        val_mae = float(evaluate(fn, "val")["mae_h"].mean())
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_mae": val_mae})
        if val_mae < best - 1e-4:
            best, wait = val_mae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE: break
    train_minutes = (time.time() - t0) / 60

    model.load_state_dict(best_state); model.eval()
    test = evaluate(fn, "test", collect_station0=(seed == SEEDS[0]),
                    attention_model=model.net if isinstance(model.net, HybridNet) and model.net.use_attention else None)
    result = {"name": name, **{k: spec[k] for k in ("backbone", "variant", "group", "mode", "alpha", "k")}, "seed": seed,
              "n_inputs": len(spec["feat"]), "params": sum(p.numel() for p in model.parameters()),
              "latency_ms": latency_ms(model), "train_minutes": train_minutes,
              "lam": model.lam.detach().cpu().numpy() if hasattr(model, "lam") else None,
              "epochs_run": len(history), "best_val_mae": best, "history": history, **test}
    pickle.dump(result, open(cache, "wb"))
    print(f"[{name:46s} seed {seed}] ep {len(history):2d}  val MAE {best:6.2f}  test MAE {test['mae_h'].mean():6.2f}  "
          f"1 h {test['mae_h'][0]:5.2f}  24 h {test['mae_h'][-1]:5.2f}  ({train_minutes:.1f} min)")
    return result

# %%
# ===== 8. NAIVE REFERENCE FORECASTS (no training) =====
def persistence(x, s_idx, t_idx):                                # the last observed value, repeated
    return PM_RAW[s_idx, t_idx][:, None].expand(-1, HORIZON)
def seasonal_naive(x, s_idx, t_idx):                             # the value at the same hour one day earlier
    return PM_RAW[s_idx[:, None], t_idx[:, None] + OUT_OFF - 24]

LAM0_T = torch.tensor(LAM0, device=DEVICE, dtype=torch.float32)
def damped_persistence(x, s_idx, t_idx):                         # last value, pulled toward the long-run mean as the horizon grows
    return PM_MU + LAM0_T * (PM_RAW[s_idx, t_idx][:, None] - PM_MU)

NAIVE = []
for nm_, fn_ in [("Persistence", persistence), ("Damped persistence", damped_persistence), ("Seasonal naive (24 h)", seasonal_naive)]:
    r = evaluate(fn_, "test", collect_station0=True)
    NAIVE.append({"name": nm_, "backbone": nm_, "variant": "naive", "group": "naive", "mode": "naive", "alpha": 0.0, "k": 0,
                  "seed": -1, "n_inputs": 1, "params": 0, "latency_ms": float("nan"), "train_minutes": 0.0, "epochs_run": 0,
                  "best_val_mae": float(evaluate(fn_, "val")["mae_h"].mean()), "history": [], "lam": None, **r})
    print(f"[{nm_:46s}] test MAE {r['mae_h'].mean():6.2f}  1 h {r['mae_h'][0]:5.2f}  24 h {r['mae_h'][-1]:5.2f}")

# %%
# ===== 9. TRAIN EVERY CONFIGURATION WITH EVERY SEED (the long step) =====
t_all = time.time()
RUNS = [run(name, seed) for name in SPECS for seed in SEEDS]
print(f"All runs done in {(time.time() - t_all) / 60:.1f} minutes")

# %%
# ===== 10. RESULT TABLES =====
ALL = NAIVE + RUNS
band_names = [f"{PM_BINS[i]:g}-{PM_BINS[i + 1]:g}" if PM_BINS[i + 1] < 1e8 else f">{PM_BINS[i]:g}" for i in range(NB)]
SEV = NB - 1                                                     # index of the most polluted band
ident = lambda r: {k: r[k] for k in KEYS}
def scores(tp, fp, fn):                                          # probability of detection, false-alarm ratio, critical success index
    d = lambda a, b: float(a / b) if b > 0 else float("nan")
    return d(tp, tp + fn), d(fp, tp + fp), d(tp, tp + fp + fn)

rows = []
for r in ALL:
    row = {**ident(r), "params": r["params"], "n_inputs": r["n_inputs"], "latency_ms": r["latency_ms"],
           "train_minutes": r["train_minutes"], "epochs_run": r["epochs_run"], "best_val_mae": r["best_val_mae"],
           "mae": r["mae_h"].mean(), "rmse": float(np.sqrt((r["rmse_h"] ** 2).mean())), "r2": r["r2_h"].mean()}
    row.update({f"mae_h{h}": r["mae_h"][h - 1] for h in REPORT_H})
    row.update({f"rmse_h{h}": r["rmse_h"][h - 1] for h in REPORT_H})
    row.update({f"mae_obs_{band_names[i]}": r["band_mae"][i] for i in range(NB)})          # by observed level
    row.update({f"bias_obs_{band_names[i]}": r["band_bias"][i] for i in range(NB)})
    row.update({f"mae_origin_{band_names[i]}": r["oband_mae"][i] for i in range(NB)})      # by level at forecast time
    for k, thr in enumerate(EXCEED):
        row[f"pod_{thr}"], row[f"far_{thr}"], row[f"csi_{thr}"] = scores(r["tp"][k].sum(), r["fp"][k].sum(), r["fn"][k].sum())
    rows.append(row)
per_run = pd.DataFrame(rows); per_run.to_csv(RESULTS_DIR / "results_per_run.csv", index=False)

num = [c for c in per_run.columns if c not in KEYS]
summary = per_run.groupby([k for k in KEYS if k != "seed"], sort=False)[num].agg(["mean", "std"])
summary.columns = [f"{a}_{b}" for a, b in summary.columns]
summary = summary.reset_index()
summary["n_seeds"] = [int((per_run.name == m).sum()) for m in summary.name]
P = summary[summary.name == "Persistence"].iloc[0]
summary["skill_vs_persistence_pct"] = 100 * (1 - summary.mae_mean / P.mae_mean)
base_mae = {b: summary.loc[summary.name == f"{b} | {BASELINE_VARIANT}", "mae_mean"].iloc[0] for b in BACKBONES}
summary["gain_vs_direct_pct"] = [100 * (1 - m / base_mae[b]) if b in base_mae else float("nan")
                                 for b, m in zip(summary.backbone, summary.mae_mean)]
summary.to_csv(RESULTS_DIR / "summary.csv", index=False)

pd.DataFrame([{**ident(r), "horizon": h + 1, "mae": r["mae_h"][h], "rmse": r["rmse_h"][h], "r2": r["r2_h"][h],
               **{f"mae_obs_{band_names[i]}": r["band_mae_h"][i, h] for i in range(NB)},
               **{f"mae_origin_{band_names[i]}": r["oband_mae_h"][i, h] for i in range(NB)},
               **{f"csi_{thr}": scores(r["tp"][k, h], r["fp"][k, h], r["fn"][k, h])[2] for k, thr in enumerate(EXCEED)}}
              for r in ALL for h in range(HORIZON)]).to_csv(RESULTS_DIR / "results_by_horizon.csv", index=False)
pd.DataFrame([{**ident(r), "station": station_ids[s], "mae": np.nanmean(r["station_mae_h"][s]),
               **{f"mae_h{h}": r["station_mae_h"][s, h - 1] for h in REPORT_H},
               **{f"mae_obs_{band_names[i]}": r["station_band_mae"][s, i] for i in range(NB)}}
              for r in ALL for s in range(S)]).to_csv(RESULTS_DIR / "station_mae.csv", index=False)
pd.DataFrame({"pm25_band": band_names, "by_observed_level_hours": ALL[0]["band_n"],
              "by_observed_level_pct": 100 * ALL[0]["band_n"] / ALL[0]["band_n"].sum(),
              "by_level_at_forecast_time_hours": ALL[0]["oband_n"],
              "by_level_at_forecast_time_pct": 100 * ALL[0]["oband_n"] / ALL[0]["oband_n"].sum()}).to_csv(RESULTS_DIR / "band_counts.csv", index=False)
pd.DataFrame([{**ident(r), **h} for r in RUNS for h in r["history"]]).to_csv(RESULTS_DIR / "training_history.csv", index=False)

# paired Wilcoxon signed-rank tests across stations (seed-averaged station errors), per backbone
def st_mean(name, getter):
    return np.nanmean(np.stack([getter(r) for r in ALL if r["name"] == name]), axis=0)
def paired(a, b):
    ok = ~(np.isnan(a) | np.isnan(b)); a, b = a[ok], b[ok]
    try: p = float(wilcoxon(a, b).pvalue)
    except ValueError: p = float("nan")
    return {"n_stations": int(ok.sum()), "mean_a": float(a.mean()), "mean_b": float(b.mean()),
            "a_better_at": int((a < b).sum()), "wilcoxon_p": p}
SUBSETS = [("1-24 h mean", lambda r: np.nanmean(r["station_mae_h"], axis=1))] + \
          [(f"{h} h", (lambda h_: lambda r: r["station_mae_h"][:, h_ - 1])(h)) for h in (REPORT_H[0], REPORT_H[-1])]
tests = []
for b in BACKBONES:
    for v in [x for x in VARIANTS if x != BASELINE_VARIANT]:
        for label, getter in SUBSETS:
            tests.append({"backbone": b, "a": v, "b": BASELINE_VARIANT, "subset": label,
                          **paired(st_mean(f"{b} | {v}", getter), st_mean(f"{b} | {BASELINE_VARIANT}", getter))})
    for v in (BASELINE_VARIANT, "DPR", PROPOSED_VARIANT):
        for ref in ("Persistence", "Damped persistence", "NLinear | Direct", "DLinear | Direct"):
            for label, getter in SUBSETS:
                tests.append({"backbone": b, "a": v, "b": ref, "subset": label,
                              **paired(st_mean(f"{b} | {v}", getter), st_mean(ref, getter))})
tests = pd.DataFrame(tests); tests.to_csv(RESULTS_DIR / "wilcoxon_tests.csv", index=False)

# example forecasts for the first station (first seed) with the true values
s0 = ORIGINS["test"][0] == 0; t0_idx = ORIGINS["test"][1][s0]
example = {"origin_time": times[t0_idx]}
for k, h in enumerate(REPORT_H):
    example[f"truth_h{h}"] = raw[0, t0_idx + h, 0]
    for r in ALL:
        if "station0_pred" in r and len(r["station0_pred"]) == len(t0_idx) and r["group"] in ("naive", "main"):
            example[f"{r['name']}_h{h}"] = r["station0_pred"][:, k]
example = pd.DataFrame(example); example.to_csv(RESULTS_DIR / "example_forecasts_station0.csv", index=False)

lam_tab = pd.DataFrame({"horizon": np.arange(1, HORIZON + 1), "training_autocorrelation": LAM0})
for r in RUNS:
    if r.get("lam") is not None and r["mode"] == "damped": lam_tab[f"{r['name']}_seed{r['seed']}"] = r["lam"]
lam_tab.to_csv(RESULTS_DIR / "anchor_weights.csv", index=False)

att = pd.DataFrame({"hours_before_origin": np.arange(LOOKBACK - 1, -1, -1)})
for r in RUNS:
    if "attention" in r: att[f"{r['name']}_seed{r['seed']}"] = r["attention"]
att.to_csv(RESULTS_DIR / "attention_profile.csv", index=False)

run_info = {
    "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "quick_test": QUICK_TEST, "notebook_version": 3,
    "dataset": "KnowAir-V2", "region": REGION, "dataset_source": DATA_SOURCE, "variables": VARS, "target": TARGET,
    "feature_names": FEATURE_NAMES, "n_stations_in_file": int(n_all), "stations_used": station_ids,
    "periods": {"train": TRAIN_YEARS, "val": VAL_YEARS, "test": TEST_YEARS},
    "windows": {k: int(len(v[0])) for k, v in ORIGINS.items()},
    "scaling": {"method": "z-score with training-period mean and std over the used stations", "pm25_mean": PM_MU, "pm25_std": PM_SD},
    "method": {"direct": "y_hat = mu + sd * f(x)", "residual": "y_hat = y_last + sd * f(x)",
               "damped (DPR)": "y_hat = mu + lam_h * (y_last - mu) + sd * f(x); lam_h learned per horizon, initialised at the training autocorrelation",
               "damped_persistence_baseline": "y_hat = mu + lam_h * (y_last - mu) with lam_h = training autocorrelation at lag h",
               "training_autocorrelation": [float(v) for v in LAM0],
               "neighbours": f"past PM2.5 of the K nearest stations (from all {int(n_all)} in the file) plus their east/north offset in 100 km; K = {K_NEIGH}",
               "neighbour_distance_km": {"nearest_median": float(np.median(neigh_km[:, 0])),
                                         f"rank_{min(K_NEIGH, K_MAX)}_median": float(np.median(neigh_km[:, min(K_NEIGH, K_MAX) - 1]))},
               "k_sweep": K_SWEEP, "focus_backbone": FOCUS,
               "episode_weight": f"w = 1 + alpha * min(y, {W_CAP:g}) / {W_REF:g}; loss = mean(w * e^2) / mean(w), e standardized",
               "alpha_sweep": ALPHA_SWEEP, "evaluation": "forecasts clipped at zero; all metrics unweighted"},
    "settings": {"lookback_h": LOOKBACK, "horizon_h": HORIZON, "seeds": SEEDS, "max_epochs": EPOCHS, "patience": PATIENCE,
                 "batch_size": BATCH_SIZE, "lr": LR, "weight_decay": WEIGHT_DECAY, "hidden": HIDDEN, "dropout": DROPOUT,
                 "train_stride": TRAIN_STRIDE, "eval_stride": EVAL_STRIDE, "optimizer": "AdamW", "scheduler": "cosine",
                 "grad_clip": 1.0, "model_selection": "lowest unweighted validation MAE (same rule for every configuration)",
                 "forecast_type": "direct multi-output, past observations only (no future meteorology)",
                 "pm25_bands": PM_BINS, "exceedance_thresholds": EXCEED},
    "hardware": {"gpu": GPU_NAME, "cpu": platform.processor() or platform.machine()},
    "software": {"python": platform.python_version(), "torch": torch.__version__, "xarray": xr.__version__,
                 "numpy": np.__version__, "pandas": pd.__version__},
    "total_minutes": (time.time() - t_all) / 60,
}
json.dump(run_info, open(RESULTS_DIR / "run_info.json", "w"), indent=2, default=str)

pd.set_option("display.width", 250); pd.set_option("display.float_format", "{:.2f}".format); pd.set_option("display.max_rows", 300)
print(summary[["name", "mae_mean", "mae_std", "mae_h1_mean", "mae_h6_mean", "mae_h24_mean", "gain_vs_direct_pct",
               f"csi_{EXCEED[-1]}_mean"]].to_string(index=False))
if len(tests): print(); print(tests[tests.subset == "1-24 h mean"].to_string(index=False))

# %%
# ===== 11. FIGURES FOR THE PAPER (300-dpi PNG and vector PDF) =====
if ONLY_BASELINES:
    print("Figures are skipped in this baseline-only run.")
else:
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "savefig.bbox": "tight", "savefig.dpi": 300})
    VCOL = {"Persistence": "#777777", "Direct": "#E69F00", "DPR": "#56B4E9", "Direct + NB": "#CC79A7", "DPR + NB": "#0072B2"}
    VMARK = {"Persistence": "x", "Direct": "s", "DPR": "^", "Direct + NB": "D", "DPR + NB": "o"}
    VLAB = {**{v: v for v in VCOL}, PROPOSED_VARIANT: f"{PROPOSED_VARIANT} (proposed)"}
    def save_fig(fig, name):
        for ext in ("png", "pdf"): fig.savefig(RESULTS_DIR / f"{name}.{ext}")
        plt.show(); plt.close(fig)
    hs = np.arange(1, HORIZON + 1)
    nm = lambda v, b=None: "Persistence" if v == "Persistence" else f"{b or FOCUS} | {v}"
    def mean_std(name, getter):
        a = np.stack([getter(r) for r in ALL if r["name"] == name])
        return np.nanmean(a, 0), (np.nanstd(a, 0) if len(a) > 1 else np.zeros_like(a[0], dtype=float))
    col_stats = lambda name, col: (per_run[per_run.name == name][col].mean(), per_run[per_run.name == name][col].std(ddof=0))

    # Fig. A  the four formulations on every backbone
    bk = list(BACKBONES); nv = len(VARIANTS)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for a, col, ttl in [(ax[0], "mae", "(a) Mean over 1 to 24 h"), (ax[1], f"mae_h{REPORT_H[0]}", f"(b) {REPORT_H[0]} h ahead")]:
        for k, v in enumerate(VARIANTS):
            st = [col_stats(nm(v, b), col) for b in bk]
            a.errorbar(np.arange(len(bk)) + (k - (nv - 1) / 2) * 0.17, [m for m, _ in st], yerr=[s_ for _, s_ in st],
                       fmt=VMARK[v], color=VCOL[v], ms=5, capsize=2.5, lw=1, label=VLAB[v])
        a.axhline(P[col + "_mean"], color=VCOL["Persistence"], ls="--", lw=1, label="Persistence")
        a.set_xticks(range(len(bk))); a.set_xticklabels(bk, rotation=25, ha="right"); a.set_ylabel("Test MAE (µg/m³)"); a.set_title(ttl)
        a.grid(axis="x", visible=False)
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=7.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout(); save_fig(fig, "fig_formulations_by_backbone")

    # Fig. B  error versus horizon for the focus backbone, and gain over the direct baseline
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    base_h, _ = mean_std(nm(BASELINE_VARIANT), lambda r: r["mae_h"])
    for v in VCOL:
        m, sd_ = mean_std(nm(v), lambda r: r["mae_h"])
        style = dict(color=VCOL[v], marker=VMARK[v], ms=3.5, markevery=3, lw=1.8 if v == PROPOSED_VARIANT else 1.2,
                     ls="--" if v == "Persistence" else "-", label=VLAB[v])
        ax[0].plot(hs, m, **style); ax[0].fill_between(hs, m - sd_, m + sd_, color=VCOL[v], alpha=0.15, lw=0)
        if v not in ("Persistence", BASELINE_VARIANT):
            ax[1].plot(hs, 100 * (1 - m / base_h), **style)
    ax[1].axhline(0, color=VCOL[BASELINE_VARIANT], lw=1)
    ax[0].set(xlabel="Forecast horizon (hours)", ylabel="Test MAE (µg/m³)", title=f"(a) {FOCUS}: error by horizon")
    ax[1].set(xlabel="Forecast horizon (hours)", ylabel=f"MAE reduction vs. {BASELINE_VARIANT} (%)", title="(b) Gain over the direct baseline")
    for a in ax: a.set_xticks([1, 6, 12, 18, 24])
    ax[0].legend(frameon=False, fontsize=7.5); ax[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); save_fig(fig, "fig_error_vs_horizon")

    # Fig. C  error by pollution level: by the observed level, and by the level known at forecast time
    show_v = ["Persistence", BASELINE_VARIANT, PROPOSED_VARIANT]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = 0.8 / len(show_v)
    for a, key, nkey, ttl in [(ax[0], "band_mae", "band_n", "(a) By observed level"), (ax[1], "oband_mae", "oband_n", "(b) By level at forecast time")]:
        keep = np.where(ALL[0][nkey] > 0)[0]
        for k, v in enumerate(show_v):
            m, sd_ = mean_std(nm(v), lambda r: r[key][keep])
            a.bar(np.arange(len(keep)) + (k - (len(show_v) - 1) / 2) * w, m, w * 0.92, yerr=sd_, color=VCOL[v], label=VLAB[v], error_kw={"lw": 0.6})
        a.set_xticks(range(len(keep))); a.set_xticklabels([band_names[i] for i in keep])
        a.set(xlabel="PM2.5 level (µg/m³)", ylabel="Test MAE (µg/m³)", title=ttl); a.grid(axis="x", visible=False)
    ax[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout(); save_fig(fig, "fig_error_by_pollution_level")

    # Fig. D  episode-weighted loss: what it gains in polluted hours and what it costs overall
    sweep = [(0.0, nm(PROPOSED_VARIANT))] + sorted((SPECS[n]["alpha"], n) for n in SPECS if SPECS[n]["group"] == "alpha_sweep")
    sev_col = f"mae_obs_{band_names[SEV]}"
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for a, col, ttl, lab in [(ax[0], "mae", "(a) All hours", "Test MAE (µg/m³)"), (ax[1], sev_col, f"(b) Observed {band_names[SEV]}", "Test MAE (µg/m³)"),
                             (ax[2], f"csi_{EXCEED[-1]}", f"(c) Warning skill, >{EXCEED[-1]}", "Critical success index")]:
        st = [col_stats(n, col) for _, n in sweep]
        a.errorbar([al for al, _ in sweep], [m for m, _ in st], yerr=[s_ for _, s_ in st], fmt="o-", color=VCOL[PROPOSED_VARIANT],
                   ms=4, capsize=2.5, lw=1.3, label=PROPOSED_VARIANT)
        a.axhline(col_stats(nm(BASELINE_VARIANT), col)[0], color=VCOL[BASELINE_VARIANT], ls="-.", lw=1, label=BASELINE_VARIANT)
        a.axhline(P[col + "_mean"], color=VCOL["Persistence"], ls="--", lw=1, label="Persistence")
        a.set(xlabel="Episode weight α", ylabel=lab); a.set_title(ttl, fontsize=9); a.set_xticks([al for al, _ in sweep])
    ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); save_fig(fig, "fig_alpha_tradeoff")

    # Fig. G  the learned anchor weight per horizon (how much of the last value is kept)
    cols = [c for c in lam_tab.columns if c.startswith(nm(PROPOSED_VARIANT) + "_seed")]
    if cols:
        fig, ax = plt.subplots(figsize=(3.5, 2.5))
        ax.plot(lam_tab.horizon, lam_tab.training_autocorrelation, color="#777777", ls="--", lw=1.2, label="Training autocorrelation (start)")
        for b_ in BACKBONES:
            c_ = [c for c in lam_tab.columns if c.startswith(nm(PROPOSED_VARIANT, b_) + "_seed")]
            if c_: ax.plot(lam_tab.horizon, lam_tab[c_].mean(1), lw=1.2, label=f"{b_} (learned)")
        ax.set(xlabel="Forecast horizon (hours)", ylabel="Anchor weight λ"); ax.set_xticks([1, 6, 12, 18, 24])
        ax.legend(frameon=False, fontsize=6.5); fig.tight_layout(); save_fig(fig, "fig_anchor_weights")

    # Fig. E  example forecasts during the most polluted two weeks at the first station
    n_show = min(len(example), 24 * 14 // EVAL_STRIDE)
    roll = pd.Series(example[f"truth_h{REPORT_H[-1]}"]).rolling(n_show, min_periods=n_show).mean().fillna(-1).values
    start = max(int(np.argmax(roll)) - n_show + 1, 0); win = example.iloc[start:start + n_show]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.0), sharex=True)
    for a, h in zip(ax, (REPORT_H[1], REPORT_H[-1])):
        tt = win.origin_time + pd.Timedelta(hours=h)
        a.plot(tt, win[f"truth_h{h}"], color="black", lw=1.4, label="Observed")
        for v in (BASELINE_VARIANT, PROPOSED_VARIANT):
            if f"{nm(v)}_h{h}" in win: a.plot(tt, win[f"{nm(v)}_h{h}"], color=VCOL[v], lw=1.1, label=f"{FOCUS}, {VLAB[v]}")
        a.set_ylabel("PM2.5 (µg/m³)"); a.set_title(f"{h}-hour-ahead forecast", loc="left", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper right"); fig.autofmt_xdate(rotation=0, ha="center")
    fig.tight_layout(); save_fig(fig, "fig_example_episode")

    # Fig. F  component ablation of the hybrid model (direct output)
    abl = [n for n in SPECS if SPECS[n]["group"] == "ablation"]
    if abl:
        names = [nm(BASELINE_VARIANT, HYBRID)] + abl; vals = [per_run[per_run.name == n].mae for n in names]
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        ax.bar(range(len(names)), [v.mean() for v in vals], yerr=[v.std(ddof=0) for v in vals], capsize=3,
               color=["#E69F00"] + ["#F3CF85"] * (len(names) - 1), width=0.65)
        for i, v in enumerate(vals): ax.text(i, v.mean() + v.std(ddof=0), f"{v.mean():.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(["Full hybrid"] + [SPECS[n]["variant"] for n in abl], rotation=25, ha="right")
        lo = min(v.mean() for v in vals); hi = max(v.mean() + v.std(ddof=0) for v in vals)
        ax.set_ylim(lo - 0.6 * (hi - lo + 1e-6), hi + 0.3 * (hi - lo + 1e-6)); ax.set_ylabel("Test MAE (µg/m³), 1 to 24 h mean")
        ax.grid(axis="x", visible=False); fig.tight_layout(); save_fig(fig, "fig_hybrid_ablation")

# %%
# ===== 12. PACK THE RESULTS AND DOWNLOAD =====
zip_path = BASE_DIR / f"{RESULTS_DIR.name}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(RESULTS_DIR.iterdir()):
        if f.is_file(): z.write(f, f"{RESULTS_DIR.name}/{f.name}")
print("Saved:", zip_path, f"({os.path.getsize(zip_path) / 1e6:.1f} MB)")
if IN_COLAB:
    from google.colab import files
    files.download(str(zip_path))
