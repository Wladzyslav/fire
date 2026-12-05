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

st.set_page_config(page_title="Spatial AI & BigData Wildfire System", layout="wide")

# --- 1. ПРОДВИНУТАЯ АРХИТЕКТУРА PYTORCH: RESIDUAL TABULAR MLP ---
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

# --- 2. ГЕОПРОСТРАНСТВЕННЫЕ ФУНКЦИИ UBER H3 (ГРАФ СОСЕДСТВА k=1, k=2) ---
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

# --- 4. СБОР ГЕТЕРОГЕННЫХ ДАННЫХ ---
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
# --- 5. ОБУЧЕНИЕ И 5-FOLD КРОСС-ВАЛИДАЦИЯ (3 СЕМЕСТР МО) ---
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
def run_5fold_experiment(_df_cells, _h3_counts, _h3_frp):
    pos_df = _df_cells[['lat', 'lon', 'temp', 'humidity', 'wind', 'precip', 'lag1_fires', 'lag2_fires', 'lag1_frp']].copy()
    pos_df['target'] = 1

    np.random.seed(42)
    n_neg = len(pos_df)
    neg_lats = np.random.uniform(-45, 70, n_neg)
    neg_lons = np.random.uniform(-140, 160, n_neg)
    neg_h3 = [latlon_to_h3(la, lo, 3) for la, lo in zip(neg_lats, neg_lons)]
    neg_w = fetch_live_weather(neg_lats, neg_lons)

    neg_df = pd.DataFrame({
        'lat': neg_lats, 'lon': neg_lons,
        'temp': [d['temp'] for d in neg_w],
        'humidity': [d['humidity'] for d in neg_w],
        'wind': [d['wind'] for d in neg_w],
        'precip': [d['precip'] for d in neg_w],
        'lag1_fires': [sum(_h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 1)) for idx in neg_h3],
        'lag2_fires': [sum(_h3_counts.get(nb, 0) for nb in get_h3_ring(idx, 2)) for idx in neg_h3],
        'lag1_frp': [np.mean([_h3_frp.get(nb, 0.0) for nb in get_h3_ring(idx, 1)]) for idx in neg_h3],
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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {"Logistic Regression (Baseline)": [], "HistGradientBoosting (Tabular SOTA)": [], "Residual MLP (PyTorch Deep Learning)": [], "Ensemble (ResMLP + GBDT)": []}
    oof_preds = {k: np.zeros(len(y)) for k in results}

    for tr_idx, va_idx in skf.split(X, y):
        sc = StandardScaler()
        X_tr, X_va = sc.fit_transform(X[tr_idx]), sc.transform(X[va_idx])
        y_tr, y_va = y[tr_idx], y[va_idx]

        lr = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
        p_lr = lr.predict_proba(X_va)[:, 1]

        gb = HistGradientBoostingClassifier(max_depth=4, l2_regularization=1.0, random_state=42).fit(X_tr, y_tr)
        p_gb = gb.predict_proba(X_va)[:, 1]

        _, p_nn = train_res_mlp(X_tr, y_tr, X_va)
        p_ens = 0.5 * p_nn + 0.5 * p_gb

        for name, pr in zip(results.keys(), [p_lr, p_gb, p_nn, p_ens]):
            oof_preds[name][va_idx] = pr
            results[name].append({
                "ROC-AUC": roc_auc_score(y_va, pr),
                "PR-AUC": average_precision_score(y_va, pr),
                "F1": f1_score(y_va, (pr > 0.5).astype(int)),
                "Brier": brier_score_loss(y_va, pr)
            })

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
    final_nn, _ = train_res_mlp(X_all_sc, y, X_all_sc)
    final_gb = HistGradientBoostingClassifier(max_depth=4, l2_regularization=1.0, random_state=42).fit(X_all_sc, y)

    perm = permutation_importance(final_gb, X_all_sc, y, n_repeats=10, random_state=42, scoring='roc_auc')
    xai_df = pd.DataFrame({
        "Признак": feat_names_ru,
        "Важность (Δ ROC-AUC)": np.maximum(0, perm.importances_mean),
        "Std": perm.importances_std
    }).sort_values("Важность (Δ ROC-AUC)", ascending=True)

    return pd.DataFrame(summary_rows), oof_preds, y, xai_df, final_scaler, final_nn, final_gb, feat_cols
# --- ИНТЕРФЕЙС ПРИЛОЖЕНИЯ ---
st.title("🌍 Пространственно-метеорологическая система анализа пожаров (Spatial ML & NoSQL)")
st.markdown("Магистерский проект (БГУИР, 3 семестр МО): **NASA FIRMS + Open-Meteo ➔ MongoDB (NoSQL) ➔ Граф H3 (k=1,2) + Residual MLP & XAI**")

default_nasa = st.secrets.get("NASA_KEY", "") if hasattr(st, "secrets") else ""
default_mongo = st.secrets.get("MONGO_URI", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("1. Потоки данных")
    nasa_key = st.text_input("NASA FIRMS MAP_KEY", value=default_nasa, type="password")
    uploaded_csv = st.file_uploader("Или загрузите CSV-файл NASA", type=["csv"])
    st.header("2. Хранилище NoSQL (MongoDB)")
    mongo_uri = st.text_input("MongoDB Connection URI", value=default_mongo, type="password")
    save_to_db = st.checkbox("Сохранять срезы в MongoDB", value=True)
    st.header("3. Фильтры отображения")
    risk_threshold = st.slider("Порог вероятности риска (%)", 0, 95, 20)
    st.caption("Магистратура БГУИР | 3 семестр (Машинное обучение)")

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
    with st.spinner("Сбор спутниковых данных NASA FIRMS..."):
        df_raw, used_src, err_msg = fetch_nasa_fires(nasa_key)
        if err_msg and df_raw.empty:
            st.error(err_msg)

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

with st.spinner("Загрузка живых метеоданных Open-Meteo и расчет признаков..."):
    w_docs = fetch_live_weather(df_cells['lat'].values, df_cells['lon'].values)
    df_cells['temp'] = [d['temp'] for d in w_docs]
    df_cells['humidity'] = [d['humidity'] for d in w_docs]
    df_cells['wind'] = [d['wind'] for d in w_docs]
    df_cells['precip'] = [d['precip'] for d in w_docs]

with st.spinner("Выполнение 5-Fold кросс-валидации (ResMLP + GBDT) и XAI..."):
    df_cv_summary, oof_preds, y_cv, xai_df, scaler_f, model_nn, model_gb, feat_cols = run_5fold_experiment(df_cells, h3_counts, h3_frp)

df_cells['lat_sin'], df_cells['lat_cos'] = np.sin(np.radians(df_cells['lat'])), np.cos(np.radians(df_cells['lat']))
df_cells['lon_sin'], df_cells['lon_cos'] = np.sin(np.radians(df_cells['lon'])), np.cos(np.radians(df_cells['lon']))
df_cells['vpd_proxy'] = df_cells['temp'] * (100.0 - df_cells['humidity']) / 100.0
df_cells['log_lag1'] = np.log1p(df_cells['lag1_fires'])
df_cells['log_lag2'] = np.log1p(df_cells['lag2_fires'])

X_map_sc = scaler_f.transform(df_cells[feat_cols].values.astype(np.float32))
with torch.no_grad():
    p_nn_map = model_nn(torch.tensor(X_map_sc, dtype=torch.float32)).numpy().flatten()
p_gb_map = model_gb.predict_proba(X_map_sc)[:, 1]
df_cells['risk_prob'] = 0.5 * p_nn_map + 0.5 * p_gb_map
df_cells['risk_pct'] = (df_cells['risk_prob'] * 100).round(1)

nosql_documents = []
ts_now = datetime.now(timezone.utc).isoformat()
for idx, row in df_cells.iterrows():
    nosql_documents.append({
        "h3_index": row['h3_index'],
        "timestamp_utc": ts_now,
        "source_satellite": used_src,
        "spatial_graph_h3": {
            "ring_k1_hotspots": int(row['lag1_fires']),
            "ring_k2_hotspots": int(row['lag2_fires']),
            "ring_k1_mean_frp": float(row['lag1_frp'])
        },
        "weather_context": w_docs[idx] if idx < len(w_docs) else {},
        "ai_ensemble_inference": {
            "architecture": "0.5*ResidualMLP + 0.5*HistGBDT",
            "fire_risk_probability": round(float(row['risk_prob']), 4)
        }
    })

if db is not None and save_to_db and nosql_documents:
    try:
        db["spatial_fire_analytics"].insert_many(nosql_documents)
    except Exception:
        pass
def get_color(prob):
    if prob < 0.35:
        return [46, 204, 113, 150]
    elif prob < 0.65:
        return [243, 156, 18, 190]
    else:
        return [231, 76, 60, 230]

df_show = df_cells[df_cells['risk_pct'] >= risk_threshold].copy()
df_show['color'] = df_show['risk_prob'].apply(get_color)

tab1, tab2, tab3 = st.tabs(["🗺️ 3D-Карта Spatial-ансамбля", "🔬 5-Fold Кросс-валидация и XAI", "🗄️ NoSQL-хранилище (MongoDB)"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Кластеров H3", len(df_cells))
    c2.metric("Критический риск (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
    c3.metric("Сред. соседей в кольце k=1", f"{df_show['lag1_fires'].mean():.1f}")
    c4.metric("Макс. мощность (FRP)", f"{df_show['frp'].max() if not df_show.empty else 0} МВт")

    layer = pdk.Layer(
        "H3HexagonLayer", df_show, pickable=True, filled=True, extruded=True,
        get_hexagon="h3_index", get_fill_color="color", get_elevation="risk_prob", elevation_scale=300000
    )
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=15.0, longitude=20.0, zoom=1.4, pitch=35),
        tooltip={"text": "H3: {h3_index}\nОчагов: {fire_count} | Соседи (k=1/k=2): {lag1_fires}/{lag2_fires}\nПрогноз ансамбля ИИ: {risk_pct}%\nТемп: {temp}°C | Влажность: {humidity}%"}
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
        for name in ["Residual MLP (PyTorch Deep Learning)", "HistGradientBoosting (Tabular SOTA)", "Ensemble (ResMLP + GBDT)"]:
            prob_true, prob_pred = calibration_curve(y_cv, oof_preds[name], n_bins=8)
            fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines+markers', name=name))
        fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', line=dict(dash='dash', color='gray'), name='Идеальная калибровка'))
        fig_cal.update_layout(title="Калибровочная кривая вероятностей (Reliability Diagram)", xaxis_title="Предсказанная вероятность", yaxis_title="Фактическая доля пожаров")
        st.plotly_chart(fig_cal, use_container_width=True)

    st.subheader("2. Explainable AI (XAI): Permutation Importance признаков")
    fig_xai = px.bar(
        xai_df, x="Важность (Δ ROC-AUC)", y="Признак", error_x="Std", orientation="h",
        color="Важность (Δ ROC-AUC)", color_continuous_scale="OrRd",
        title="Вклад пространственного графа H3 и метеопризнаков в качество прогноза"
    )
    st.plotly_chart(fig_xai, use_container_width=True)

with tab3:
    st.subheader("Полиморфные документы Spatial-графа и метеоданных в MongoDB")
    if db is not None:
        total_docs = db["spatial_fire_analytics"].count_documents({})
        st.success(f"Всего документов в коллекции MongoDB `spatial_fire_analytics`: **{total_docs}**")
    st.json(nosql_documents[:2])
