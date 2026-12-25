import streamlit as st
import pandas as pd
import numpy as np
import h3
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pydeck as pdk
import plotly.express as px
import plotly.graph_objects as go
import requests
import certifi
import io
import time
from datetime import datetime, timezone
from pymongo import MongoClient
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss, roc_curve
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

from hybrid_fire_core import (
    WildfireOntologyIntegrator,
    symbolic_spatial_sde_predict,
    quantile_normalize,
)

st.set_page_config(page_title="Global Wildfire Hybrid Space & NoSQL System", layout="wide")

# --- 1. АРХИТЕКТУРА PYTORCH: RESIDUAL TABULAR MLP ---
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.block(x))

class ResidualFireNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU())
        self.res1 = ResidualBlock(hidden_dim, dropout=0.2)
        self.res2 = ResidualBlock(hidden_dim, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 1), nn.Sigmoid())

    def forward(self, x):
        h = self.in_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h)

# --- 2. ГЕОПРОСТРАНСТВЕННЫЕ ФУНКЦИИ UBER H3 ---
def latlon_to_h3(lat, lon, res=3):
    return h3.latlng_to_cell(lat, lon, res) if hasattr(h3, 'latlng_to_cell') else h3.geo_to_h3(lat, lon, res)

def h3_to_latlon(h3_idx):
    return h3.cell_to_latlng(h3_idx) if hasattr(h3, 'cell_to_latlng') else h3.h3_to_geo(h3_idx)

def get_h3_ring(h3_idx, k):
    if hasattr(h3, 'grid_disk'):
        return set(h3.grid_disk(h3_idx, k)) - set(h3.grid_disk(h3_idx, k - 1))
    return set(h3.k_ring(h3_idx, k)) - set(h3.k_ring(h3_idx, k - 1))

# --- 3. ПОДКЛЮЧЕНИЕ К NoSQL (MONGODB ATLAS) ---
@st.cache_resource
def init_mongo(uri):
    if not uri:
        return None
    try:
        client = MongoClient(uri.strip(), tlsCAFile=certifi.where(), serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        return client["wildfire_nosql_db"]
    except Exception as e:
        st.sidebar.error(f"Ошибка MongoDB: {e}")
        return None

# --- 4. СБОР РАЗНОСТРУКТУРНЫХ ДАННЫХ (CSV NASA FIRMS + JSON Open-Meteo + GeoJSON NASA EONET) ---
@st.cache_data(ttl=1800)
def fetch_nasa_fires(api_key):
    domain = "firms.modaps." + "eosdis.nasa.gov"
    path = "/api/area/" + "csv/"
    last_msg = ""
    for src in ["MODIS_NRT", "VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT"]:
        url = "https://" + domain + path + api_key.strip() + "/" + src + "/world/5"
        try:
            resp = requests.get(url, timeout=25)
            resp.raise_for_status()
            text = resp.text.strip()
            if text.startswith("latitude"):
                df = pd.read_csv(io.StringIO(text))
                if not df.empty:
                    return df, src, ""
            else:
                last_msg = f"Ответ NASA ({src}): {text[:120]}"
        except Exception as e:
            last_msg = f"Ошибка ({src}): {e}"
    return pd.DataFrame(), "", last_msg

@st.cache_data(ttl=1800)
def fetch_nasa_eonet_geojson():
    """Второй разнородный поток: полуструктурированные GeoJSON-события крупных пожаров NASA EONET v3."""
    url = "https://" + "eonet.gsfc.nasa.gov/api/v3/events?category=wildfires&status=open&limit=60"
    try:
        r = requests.get(url, timeout=12)
        if r.status_code == 200:
            return r.json().get("events", [])
    except Exception:
        pass
    return []

@st.cache_data(ttl=3600)
def fetch_live_weather(lats, lons):
    weather_docs = []
    w_domain = "api.open-" + "meteo.com"
    w_path = "/v1/forecast?"
    for i in range(0, len(lats), 25):
        lat_s = ",".join(map(str, np.round(lats[i:i+25], 2)))
        lon_s = ",".join(map(str, np.round(lons[i:i+25], 2)))
        url = (
            "https://" + w_domain + w_path
            + "latitude=" + lat_s + "&longitude=" + lon_s
            + "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
        )
        try:
            r = requests.get(url, timeout=15)
            r.raise_for_status()
            resp = r.json()
            if isinstance(resp, dict):
                resp = [resp]
            for item in resp:
                curr = item.get('current', {})
                weather_docs.append({
                    "temp": curr.get('temperature_2m', 20.0),
                    "humidity": curr.get('relative_humidity_2m', 50.0),
                    "wind": curr.get('wind_speed_10m', 10.0),
                    "precip": curr.get('precipitation', 0.0),
                    "raw_meta": {"elevation": item.get("elevation"), "timezone": item.get("timezone")}
                })
        except Exception:
            for _ in range(len(lats[i:i+25])):
                weather_docs.append({"temp": 22.0, "humidity": 45.0, "wind": 10.0, "precip": 0.0, "raw_meta": {}})
        time.sleep(0.15)
    return weather_docs
def train_res_mlp(X_tr, y_tr, X_val):
    torch.manual_seed(42)
    model = ResidualFireNet(X_tr.shape[1], hidden_dim=48)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    criterion = nn.BCELoss()
    ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1))
    loader = DataLoader(ds, batch_size=24, shuffle=True, drop_last=True)
    for _ in range(35):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
        scheduler.step()
    model.eval()
    with torch.no_grad():
        preds = model(torch.tensor(X_val, dtype=torch.float32)).numpy().flatten()
    return model, preds

@st.cache_resource(show_spinner=False)
def run_5fold_hybrid_experiment(_df_cells, _h3_counts, _h3_frp):
    pos_df = _df_cells[['h3_index', 'lat', 'lon', 'temp', 'humidity', 'wind', 'precip', 'lag1_fires', 'lag2_fires', 'lag1_frp']].copy()
    pos_df['target'] = 1

    # Стратифицированная генерация фоновых зон мониторинга (включая Беларусь и лесные пояса мира)
    np.random.seed(42)
    n_neg = len(pos_df)
    belarus_anchors = [(53.9, 27.5), (52.1, 27.5), (54.8, 29.2), (53.6, 23.8), (52.4, 30.9)]
    b_lats = [c[0] for c in belarus_anchors]
    b_lons = [c[1] for c in belarus_anchors]

    # Смешиваем фоновые точки в тех же широтах + Беларусь для честного пространственного контраста
    sampled_idx = np.random.choice(len(pos_df), size=max(n_neg - len(belarus_anchors), 1), replace=True)
    neg_lats = np.concatenate([b_lats, np.clip(pos_df['lat'].values[sampled_idx] + np.random.normal(0, 6.5, len(sampled_idx)), -50, 68)])
    neg_lons = np.concatenate([b_lons, np.clip(pos_df['lon'].values[sampled_idx] + np.random.normal(0, 12.0, len(sampled_idx)), -160, 170)])

    neg_h3 = [latlon_to_h3(la, lo, 3) for la, lo in zip(neg_lats, neg_lons)]
    # Исключаем попадание в уже горящие гексагоны
    clean_mask = [h not in _h3_counts for h in neg_h3]
    neg_lats = neg_lats[clean_mask][:n_neg]
    neg_lons = neg_lons[clean_mask][:n_neg]
    neg_h3 = [h for h, m in zip(neg_h3, clean_mask) if m][:n_neg]

    neg_w = fetch_live_weather(neg_lats, neg_lons)

    neg_df = pd.DataFrame({
        'h3_index': neg_h3,
        'lat': neg_lats, 'lon': neg_lons,
        'temp': [d['temp'] for d in neg_w],
        'humidity': [d['humidity'] for d in neg_w],
        'wind': [d['wind'] for d in neg_w],
        'precip': [d['precip'] for d in neg_w],
        'lag1_fires': [sum(_h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 1)) for idx in neg_h3],
        'lag2_fires': [sum(_h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 2)) for idx in neg_h3],
        'lag1_frp': [float(np.mean([_h3_frp.get(nb, 0.0) for nb in get_h3_ring(idx, 1)])) for idx in neg_h3],
        'target': 0
    })

    full_df = pd.concat([pos_df, neg_df], ignore_index=True)
    full_df['lat_sin'], full_df['lat_cos'] = np.sin(np.radians(full_df['lat'])), np.cos(np.radians(full_df['lat']))
    full_df['lon_sin'], full_df['lon_cos'] = np.sin(np.radians(full_df['lon'])), np.cos(np.radians(full_df['lon']))
    full_df['vpd_proxy'] = full_df['temp'] * (100.0 - full_df['humidity']) / 100.0
    full_df['log_lag1'] = np.log1p(full_df['lag1_fires'])
    full_df['log_lag2'] = np.log1p(full_df['lag2_fires'])

    feat_cols = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'temp', 'humidity', 'wind', 'precip', 'vpd_proxy', 'log_lag1', 'log_lag2', 'lag1_frp']
    feat_names_ru = [
        "Широта (sin)", "Широта (cos)", "Долгота (sin)", "Долгота (cos)",
        "Температура (°C)", "Влажность (%)", "Ветер (км/ч)", "Осадки (мм)",
        "Дефицит влажности (VPD)", "Граф H3: Соседи k=1 (log)", "Граф H3: Соседи k=2 (log)", "Граф H3: Мощность FRP соседей"
    ]

    X = full_df[feat_cols].values.astype(np.float32)
    y = full_df['target'].values

    # Символьно-физический СДУ-контур
    p_sde_all, std_sde_all = symbolic_spatial_sde_predict(full_df, n_mc=50)
    onto_integrator = WildfireOntologyIntegrator(onto_weight=0.45, beta=6.5, gamma=0.50)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_names = [
        "Logistic Regression (Baseline)",
        "HistGradientBoosting (Tabular SOTA)",
        "Символьный СДУ (Физический контур)",
        "Residual MLP (PyTorch Deep Learning)",
        "ГМИП: СДУ + ResMLP + Онтология Лина"
    ]
    results = {k: [] for k in model_names}
    oof_preds = {k: np.zeros(len(y)) for k in model_names}

    for tr_idx, va_idx in skf.split(X, y):
        sc = StandardScaler()
        X_tr, X_va = sc.fit_transform(X[tr_idx]), sc.transform(X[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        lr = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        p_lr = lr.predict_proba(X_va)[:, 1]

        gb = HistGradientBoostingClassifier(max_depth=4, l2_regularization=1.0, random_state=42).fit(X_tr, y_tr)
        p_gb = gb.predict_proba(X_va)[:, 1]

        nn_fold, p_nn_va = train_res_mlp(X_tr, y_tr, X_va)
        with torch.no_grad():
            p_nn_tr = nn_fold(torch.tensor(X_tr, dtype=torch.float32)).numpy().flatten()

        p_sde_tr = p_sde_all[tr_idx]
        p_sde_va = p_sde_all[va_idx]

        # Квантильная нормализация (Лемма 1) и онтологическое взвешивание alpha(t)
        p_sde_norm = quantile_normalize(p_sde_va, p_sde_tr)
        p_nn_norm = quantile_normalize(p_nn_va, p_nn_tr)
        alphas_va, _ = onto_integrator.compute_alpha_and_regimes(X_va, feat_cols)
        p_hyb = np.clip(alphas_va * p_sde_norm + (1.0 - alphas_va) * p_nn_norm, 0.0, 1.0)

        for name, pr in zip(model_names, [p_lr, p_gb, p_sde_va, p_nn_va, p_hyb]):
            oof_preds[name][va_idx] = pr
            results[name].append({
                "ROC-AUC": roc_auc_score(y_va, pr),
                "PR-AUC": average_precision_score(y_va, pr),
                "F1": f1_score(y_va, (pr > 0.5).astype(int)),
                "Brier": brier_score_loss(y_va, pr)
            })

    # Split Conformal Calibration по Out-of-Fold остаткам гибридной модели
    cal_scores = np.abs(y - oof_preds["ГМИП: СДУ + ResMLP + Онтология Лина"])
    q_hat_95 = float(np.quantile(cal_scores, 0.95))

    summary_rows = []
    for name, folds in results.items():
        df_f = pd.DataFrame(folds)
        summary_rows.append({
            "Модель": name,
            "ROC-AUC (5-Fold)": f"{df_f['ROC-AUC'].mean():.4f} ± {df_f['ROC-AUC'].std():.4f}",
            "PR-AUC": f"{df_f['PR-AUC'].mean():.4f} ± {df_f['PR-AUC'].std():.4f}",
            "F1-score": f"{df_f['F1'].mean():.4f}",
            "Brier Score (↓)": f"{df_f['Brier'].mean():.4f}"
        })

    final_scaler = StandardScaler()
    X_all_sc = final_scaler.fit_transform(X)
    final_nn, p_nn_all = train_res_mlp(X_all_sc, y, X_all_sc)
    final_gb = HistGradientBoostingClassifier(max_depth=4, l2_regularization=1.0, random_state=42).fit(X_all_sc, y)

    perm = permutation_importance(final_gb, X_all_sc, y, n_repeats=10, random_state=42, scoring='roc_auc')
    xai_df = pd.DataFrame({
        "Признак": feat_names_ru,
        "Важность (Δ ROC-AUC)": np.maximum(0, perm.importances_mean),
        "Std": perm.importances_std
    }).sort_values("Важность (Δ ROC-AUC)", ascending=True)

    return pd.DataFrame(summary_rows), oof_preds, y, xai_df, final_scaler, final_nn, feat_cols, full_df, p_sde_all, std_sde_all, p_nn_all, onto_integrator, q_hat_95
# --- ИНТЕРФЕЙС ПРИЛОЖЕНИЯ ---
st.title("🌍 Пространственно-метеорологическая система анализа лесных пожаров (ГМИП & NoSQL)")
st.markdown("Интеграция разнородных потоков (**NASA FIRMS + NASA EONET GeoJSON + Open-Meteo**) ➔ **NoSQL (MongoDB)** ➔ **Граф Uber H3 + Гибридная модель (СДУ + ResMLP + Онтология Лина)**")

default_nasa = st.secrets.get("NASA_KEY", "") if hasattr(st, "secrets") else ""
default_mongo = st.secrets.get("MONGO_URI", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("1. Потоки данных")
    nasa_key = st.text_input("NASA FIRMS MAP_KEY", value=default_nasa, type="password")
    uploaded_csv = st.file_uploader("Или загрузите CSV-файл NASA", type=["csv"])
    st.header("2. Хранилище NoSQL (MongoDB)")
    mongo_uri = st.text_input("MongoDB Connection URI", value=default_mongo, type="password")
    save_to_db = st.checkbox("Сохранять срезы в MongoDB (3 коллекции)", value=True)
    st.header("3. Фильтры карты мира")
    risk_threshold = st.slider("Порог вероятности риска (%)", 0, 95, 0)
    show_safe_zones = st.checkbox("Показывать безопасные зоны (зелёные ячейки H3)", value=True)
    st.caption("Белорусский государственный университет информатики и радиоэлектроники (БГУИР)")

db = init_mongo(mongo_uri)
if db is not None:
    st.sidebar.success("NoSQL MongoDB: Подключено")
else:
    st.sidebar.info("NoSQL: Локальный буфер")

df_raw = None
used_src = "CSV_Upload"
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
elif nasa_key:
    with st.spinner("Сбор спутниковых данных NASA FIRMS и EONET..."):
        df_raw, used_src, err_msg = fetch_nasa_fires(nasa_key)
        if err_msg and df_raw.empty:
            st.error(err_msg)

eonet_events = fetch_nasa_eonet_geojson()

if df_raw is None or df_raw.empty:
    st.warning("👈 Укажите **NASA FIRMS MAP_KEY** в левой панели, чтобы запустить пайплайн.")
    st.stop()

df_raw = df_raw.dropna(subset=['latitude', 'longitude']).copy()
df_raw['h3_index'] = [latlon_to_h3(lat, lon, 3) for lat, lon in zip(df_raw['latitude'], df_raw['longitude'])]

h3_counts = df_raw['h3_index'].value_counts().to_dict()
h3_frp = df_raw.groupby('h3_index')['frp'].mean().to_dict() if 'frp' in df_raw.columns else {}

agg_dict = {'latitude': 'count'}
if 'frp' in df_raw.columns:
    agg_dict['frp'] = 'mean'

df_cells = df_raw.groupby('h3_index').agg(agg_dict).rename(columns={'latitude': 'fire_count'}).reset_index()
df_cells = df_cells.sort_values('fire_count', ascending=False).head(110).copy()
df_cells['frp'] = df_cells['frp'].round(1) if 'frp' in df_cells.columns else 0.0

df_cells['lag1_fires'] = [sum(h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 1)) for idx in df_cells['h3_index']]
df_cells['lag2_fires'] = [sum(h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 2)) for idx in df_cells['h3_index']]
df_cells['lag1_frp'] = [round(float(np.mean([h3_frp.get(nb, 0.0) for nb in get_h3_ring(idx, 1)])), 1) for idx in df_cells['h3_index']]

coords = [h3_to_latlon(idx) for idx in df_cells['h3_index']]
df_cells['lat'] = [c[0] for c in coords]
df_cells['lon'] = [c[1] for c in coords]

with st.spinner("Загрузка живых метеоданных Open-Meteo..."):
    w_docs = fetch_live_weather(df_cells['lat'].values, df_cells['lon'].values)
    df_cells['temp'] = [d['temp'] for d in w_docs]
    df_cells['humidity'] = [d['humidity'] for d in w_docs]
    df_cells['wind'] = [d['wind'] for d in w_docs]
    df_cells['precip'] = [d['precip'] for d in w_docs]

with st.spinner("Обучение гибридной модели ИП (СДУ + ResMLP + Онтология Лина) и 5-Fold валидация..."):
    df_cv_summary, oof_preds, y_cv, xai_df, scaler_f, model_nn, feat_cols, full_map_df, p_sde_all, std_sde_all, p_nn_all, onto_int, q_hat_95 = run_5fold_hybrid_experiment(
        df_cells, h3_counts, h3_frp
    )

# Расчёт итогового гибридного прогноза для ВСЕХ зон мира (активных + безопасных)
X_full_sc = scaler_f.transform(full_map_df[feat_cols].values.astype(np.float32))
p_sde_norm = quantile_normalize(p_sde_all, p_sde_all)
p_nn_norm = quantile_normalize(p_nn_all, p_nn_all)
alphas_all, regimes_all = onto_int.compute_alpha_and_regimes(X_full_sc, feat_cols)

p_hybrid_all = np.clip(alphas_all * p_sde_norm + (1.0 - alphas_all) * p_nn_norm, 0.0, 1.0)
full_map_df['risk_prob'] = p_hybrid_all
full_map_df['risk_pct'] = (p_hybrid_all * 100).round(1)
full_map_df['ci_low_pct'] = (np.clip(p_hybrid_all - q_hat_95, 0.0, 1.0) * 100).round(1)
full_map_df['ci_high_pct'] = (np.clip(p_hybrid_all + q_hat_95, 0.0, 1.0) * 100).round(1)
full_map_df['alpha_sde'] = np.round(alphas_all, 3)
full_map_df['regime'] = regimes_all
full_map_df['fire_count'] = full_map_df['h3_index'].map(h3_counts).fillna(0).astype(int)

# Сохранение 3 разноструктурных коллекций в MongoDB Atlas
ts_now = datetime.now(timezone.utc).isoformat()
nosql_raw_sat = [
    {
        "source": used_src,
        "ingested_at": ts_now,
        "h3_index": row['h3_index'],
        "geometry": {"type": "Point", "coordinates": [float(row['longitude']), float(row['latitude'])]},
        "telemetry": {"frp_mw": float(row.get('frp', 0.0)), "confidence": str(row.get('confidence', 'n'))}
    }
    for _, row in df_raw.head(100).iterrows()
]
# Добавляем GeoJSON из второго источника (NASA EONET)
for ev in eonet_events[:30]:
    geoms = ev.get("geometry", [])
    if geoms and isinstance(geoms[-1].get("coordinates"), list):
        nosql_raw_sat.append({
            "source": "NASA_EONET_v3_GeoJSON",
            "event_title": ev.get("title", "Wildfire"),
            "ingested_at": ts_now,
            "geometry": {"type": "Point", "coordinates": geoms[-1]["coordinates"][:2]}
        })

nosql_weather = [
    {
        "h3_index": df_cells.iloc[idx]['h3_index'],
        "timestamp_utc": ts_now,
        "coordinates": [float(df_cells.iloc[idx]['lon']), float(df_cells.iloc[idx]['lat'])],
        "meteorology": w_docs[idx]
    }
    for idx in range(min(len(df_cells), len(w_docs)))
]

nosql_analytics = [
    {
        "h3_index": row['h3_index'],
        "timestamp_utc": ts_now,
        "spatial_graph_h3": {
            "ring_k1_hotspots": int(row['lag1_fires']),
            "ring_k2_hotspots": int(row['lag2_fires']),
            "ring_k1_mean_frp": round(float(row['lag1_frp']), 1)
        },
        "hybrid_intelligence_space": {
            "ontology_regime": row['regime'],
            "alpha_sde_weight": float(row['alpha_sde']),
            "fire_risk_probability": round(float(row['risk_prob']), 4),
            "conformal_95_interval": [float(row['ci_low_pct']), float(row['ci_high_pct'])]
        }
    }
    for _, row in full_map_df.head(120).iterrows()
]

if db is not None and save_to_db and "saved_once" not in st.session_state:
    try:
        if nosql_raw_sat:
            db["raw_satellite_events"].insert_many(nosql_raw_sat)
        if nosql_weather:
            db["weather_observations"].insert_many(nosql_weather)
        if nosql_analytics:
            db["hybrid_spatial_analytics"].insert_many(nosql_analytics)
        st.session_state["saved_once"] = True
    except Exception:
        pass

def get_zone_color(prob):
    if prob < 0.35:
        return [46, 204, 113, 165]   # Зелёный (низкая вероятность)
    elif prob < 0.65:
        return [243, 156, 18, 195]   # Жёлто-оранжевый (умеренная вероятность)
    else:
        return [231, 76, 60, 230]    # Красный (высокая вероятность)

df_show = full_map_df[full_map_df['risk_pct'] >= risk_threshold].copy()
if not show_safe_zones:
    df_show = df_show[df_show['risk_prob'] >= 0.35]
df_show['color'] = df_show['risk_prob'].apply(get_zone_color)

tab1, tab2, tab3 = st.tabs([
    "🗺️ Карта мира (Зоны вероятности пожаров)",
    "🔬 5-Fold Кросс-валидация, Онтология и XAI",
    "🗄️ NoSQL-хранилище разноструктурных данных (MongoDB)"
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Зон мониторинга H3 на карте", len(df_show))
    c2.metric("Высокий риск (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
    c3.metric("Безопасные зоны (<35%)", len(df_show[df_show['risk_prob'] < 0.35]))
    c4.metric("Средний вес доверия СДУ α(t)", f"{df_show['alpha_sde'].mean():.3f}")

    st.caption("🟢 Зелёные зоны: низкая вероятность пожара (<35%) | 🟡 Жёлтые: умеренная (35–65%) | 🔴 Красные: высокая (>65%)")

    layer = pdk.Layer(
        "H3HexagonLayer", df_show, pickable=True, filled=True, extruded=True,
        get_hexagon="h3_index", get_fill_color="color", get_elevation="risk_prob", elevation_scale=280000
    )
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=20.0, longitude=20.0, zoom=1.45, pitch=35),
        tooltip={
            "text": (
                "Зона H3: {h3_index}\n"
                "Вероятность пожара: {risk_pct}% (95% ДИ: [{ci_low_pct}%; {ci_high_pct}%])\n"
                "Режим онтологии: {regime} | Вес СДУ α(t): {alpha_sde}\n"
                "Активных очагов: {fire_count} | Соседи (k=1/k=2): {lag1_fires}/{lag2_fires}\n"
                "Темп: {temp}°C | Влажность: {humidity}% | Ветер: {wind} км/ч"
            )
        }
    ))

with tab2:
    st.subheader("1. Сравнительный анализ моделей на стратифицированной 5-Fold кросс-валидации")
    st.dataframe(df_cv_summary, use_container_width=True, hide_index=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_roc = go.Figure()
        for name, pr in oof_preds.items():
            fpr, tpr, _ = roc_curve(y_cv, pr)
            auc_val = roc_auc_score(y_cv, pr)
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', name=f"{name} (AUC={auc_val:.3f})"))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Random'))
        fig_roc.update_layout(title="Out-of-Fold ROC-кривые (5-Fold CV)", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
        st.plotly_chart(fig_roc, use_container_width=True)

        with col2:
        fig_cal = go.Figure()
        for name in [
            "Символьный СДУ (Физический контур)",
            "Residual MLP (PyTorch Deep Learning)",
            "ГМИП: СДУ + ResMLP + Онтология Лина",
        ]:
            prob_true, prob_pred = calibration_curve(y_cv, oof_preds[name], n_bins=8)
            fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines+markers', name=name))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Идеальная калибровка'))
        fig_cal.update_layout(
            title="Калибровочная кривая вероятностей (Reliability Diagram)",
            xaxis_title="Предсказанная вероятность",
            yaxis_title="Фактическая доля пожаров",
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("2. Распределение онтологических режимов и динамического веса α(t)")
    reg_df = full_map_df.groupby("regime").agg(
        Число_зон=("h3_index", "count"),
        Средняя_вероятность=("risk_pct", "mean"),
        Средний_вес_СДУ_alpha=("alpha_sde", "mean"),
    ).reset_index()
    reg_df["Средняя_вероятность"] = reg_df["Средняя_вероятность"].round(1)
    reg_df["Средний_вес_СДУ_alpha"] = reg_df["Средний_вес_СДУ_alpha"].round(3)
    st.dataframe(reg_df, use_container_width=True, hide_index=True)

    st.subheader("3. Explainable AI (XAI): Permutation Importance признаков")
    fig_xai = px.bar(
        xai_df,
        x="Важность (Δ ROC-AUC)",
        y="Признак",
        error_x="Std",
        orientation="h",
        color="Важность (Δ ROC-AUC)",
        color_continuous_scale="OrRd",
        title="Вклад пространственного графа H3 и метеопризнаков в качество прогноза",
    )
    st.plotly_chart(fig_xai, use_container_width=True)
with tab3:
    st.subheader("Архитектура NoSQL (MongoDB): 3 коллекции разноструктурных данных")
    col_stats = []
    for cname, desc in [
        ("raw_satellite_events", "GeoJSON Point + спутниковая телеметрия (NASA FIRMS + NASA EONET)"),
        ("weather_observations", "Вложенные метеорологические JSON-документы и метаданные (Open-Meteo)"),
        ("hybrid_spatial_analytics", "Граф Uber H3 (k=1,2), режим онтологии Лина, вес α(t) и 95% конформный ДИ"),
    ]:
        cnt = db[cname].count_documents({}) if db is not None else 0
        col_stats.append({"Коллекция MongoDB": cname, "Структура документа": desc, "Записей в кластере": cnt})
    st.dataframe(pd.DataFrame(col_stats), use_container_width=True, hide_index=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Пример документа 1: `raw_satellite_events` (GeoJSON)**")
        st.json(nosql_raw_sat[:1])
    with c_right:
        st.markdown("**Пример документа 2: `hybrid_spatial_analytics` (ГМИП + H3)**")
        st.json(nosql_analytics[:1])

