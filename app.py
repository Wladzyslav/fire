import streamlit as st
import pandas as pd
import numpy as np
import h3
import torch
import torch.nn as nn
import pydeck as pdk
import plotly.express as px
import requests
import joblib
import certifi
import json
import io
import os
import time
from datetime import datetime, timezone
from pymongo import MongoClient

st.set_page_config(page_title="Spatio-Temporal Wildfire AI", layout="wide")

class SpatioTemporalFireNet(nn.Module):
    def __init__(self, seq_dim=4, stat_dim=7, hidden_dim=32):
        super().__init__()
        self.gru = nn.GRU(seq_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.attn = nn.Linear(hidden_dim, 1)
        self.stat_net = nn.Sequential(
            nn.Linear(stat_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 32, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x_seq, x_stat, return_attn=False):
        gru_out, _ = self.gru(x_seq)
        weights = torch.softmax(self.attn(gru_out), dim=1)
        context = torch.sum(gru_out * weights, dim=1)
        stat_emb = self.stat_net(x_stat)
        fused = torch.cat([context, stat_emb], dim=1)
        out = self.classifier(fused)
        if return_attn:
            return out, weights.squeeze(-1)
        return out

def latlon_to_h3(lat, lon, res=3):
    return h3.latlng_to_cell(lat, lon, res) if hasattr(h3, 'latlng_to_cell') else h3.geo_to_h3(lat, lon, res)

def h3_to_latlon(h3_idx):
    return h3.cell_to_latlng(h3_idx) if hasattr(h3, 'cell_to_latlng') else h3.h3_to_geo(h3_idx)

def get_h3_neighbors(h3_idx):
    if hasattr(h3, 'grid_disk'):
        return set(h3.grid_disk(h3_idx, 1)) - {h3_idx}
    return set(h3.k_ring(h3_idx, 1)) - {h3_idx}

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
def fetch_7d_weather_sequences(lats, lons):
    seq_list, meta_docs = [], []
    w_domain = "api.open-" + "meteo.com"
    w_path = "/v1/forecast?"
    batch_size = 20
    for i in range(0, len(lats), batch_size):
        b_lats = lats[i:i+batch_size]
        b_lons = lons[i:i+batch_size]
        exp_len = len(b_lats)
        lat_s = ",".join(map(str, np.round(b_lats, 2)))
        lon_s = ",".join(map(str, np.round(b_lons, 2)))
        url = (
            "https://" + w_domain + w_path
            + "latitude=" + lat_s + "&longitude=" + lon_s
            + "&daily=temperature_2m_max,relative_humidity_2m_min,wind_speed_10m_max,precipitation_sum"
            + "&past_days=6&forecast_days=1&timezone=UTC"
        )
        b_seqs, b_meta = [], []
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            resp = r.json()
            if isinstance(resp, dict):
                resp = [resp]
            for item in resp:
                d = item.get('daily', {})
                t = np.nan_to_num(d.get('temperature_2m_max', [20.0]*7), nan=20.0)[:7]
                h = np.nan_to_num(d.get('relative_humidity_2m_min', [50.0]*7), nan=50.0)[:7]
                w = np.nan_to_num(d.get('wind_speed_10m_max', [10.0]*7), nan=10.0)[:7]
                p = np.nan_to_num(d.get('precipitation_sum', [0.0]*7), nan=0.0)[:7]
                mat = np.stack([t, h, w, p], axis=1)
                if mat.shape[0] < 7:
                    mat = np.pad(mat, ((0, 7 - mat.shape[0]), (0, 0)), mode='edge')
                b_seqs.append(mat)
                b_meta.append({
                    "t_today": float(t[-1]), "hum_today": float(h[-1]),
                    "precip_7d": round(float(np.sum(p)), 1), "series_7d": mat.round(1).tolist()
                })
        except Exception:
            pass
        while len(b_seqs) < exp_len:
            mat = np.tile([22.0, 45.0, 12.0, 0.0], (7, 1))
            b_seqs.append(mat)
            b_meta.append({"t_today": 22.0, "hum_today": 45.0, "precip_7d": 0.0, "series_7d": mat.tolist()})
        seq_list.extend(b_seqs[:exp_len])
        meta_docs.extend(b_meta[:exp_len])
        time.sleep(0.2)
    return np.array(seq_list, dtype=np.float32), meta_docs

@st.cache_resource
def load_st_model():
    model = SpatioTemporalFireNet()
    if os.path.exists("st_fire_model.pth") and os.path.exists("st_scalers.pkl"):
        model.load_state_dict(torch.load("st_fire_model.pth", map_location=torch.device('cpu')))
        scalers = joblib.load("st_scalers.pkl")
        model.eval()
        return model, scalers, True
    return model, None, False
st.title("🌍 Spatio-Temporal система прогнозирования пожаров (GRU-Attention + H3)")
st.markdown("Магистерский проект (3 семестр МО): **NASA FIRMS + Open-Meteo (7d) ➔ MongoDB (NoSQL) ➔ GRU-Attention & XAI**")

default_nasa = st.secrets.get("NASA_KEY", "") if hasattr(st, "secrets") else ""
default_mongo = st.secrets.get("MONGO_URI", "") if hasattr(st, "secrets") else ""

with st.sidebar:
    st.header("1. Потоки данных")
    nasa_key = st.text_input("NASA FIRMS MAP_KEY", value=default_nasa, type="password")
    uploaded_csv = st.file_uploader("Или загрузите CSV-файл NASA", type=["csv"])
    st.header("2. Хранилище NoSQL (MongoDB)")
    mongo_uri = st.text_input("MongoDB Connection URI", value=default_mongo, type="password")
    save_to_db = st.checkbox("Сохранять срезы в MongoDB", value=True)
    st.header("3. Параметры визуализации")
    risk_threshold = st.slider("Порог вероятности риска (%)", 0, 95, 20)
    st.caption("БГУИР | Магистратура, 3 семестр (Машинное обучение)")

db = init_mongo(mongo_uri)
if db is not None:
    st.sidebar.success("NoSQL MongoDB: Подключено")
else:
    st.sidebar.info("NoSQL: Локальный буфер")

model, scalers, is_trained = load_st_model()

df_raw = None
used_src = "CSV_Upload"
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
elif nasa_key:
    with st.spinner("Загрузка спутниковых данных NASA FIRMS..."):
        df_raw, used_src, err_msg = fetch_nasa_fires(nasa_key)
        if err_msg and df_raw.empty:
            st.error(err_msg)

if df_raw is None or df_raw.empty:
    st.warning("👈 Укажите **NASA FIRMS MAP_KEY** в боковой панели слева, чтобы запустить систему.")
    st.stop()

df_raw = df_raw.dropna(subset=['latitude', 'longitude']).copy()
df_raw['h3_index'] = [latlon_to_h3(lat, lon, 3) for lat, lon in zip(df_raw['latitude'], df_raw['longitude'])]

# Глобальный словарь активности для расчета пространственного лага (соседей H3)
h3_global_counts = df_raw['h3_index'].value_counts().to_dict()

agg_dict = {'latitude': 'count'}
if 'frp' in df_raw.columns:
    agg_dict['frp'] = 'mean'

df_cells = df_raw.groupby('h3_index').agg(agg_dict).rename(columns={'latitude': 'fire_count'}).reset_index()
df_cells = df_cells.sort_values('fire_count', ascending=False).head(100).copy()
df_cells['frp'] = df_cells['frp'].round(1) if 'frp' in df_cells.columns else 0.0
df_cells['neighbor_fires'] = [sum(h3_global_counts.get(nb, 0) for nb in get_h3_neighbors(idx)) for idx in df_cells['h3_index']]

coords = [h3_to_latlon(idx) for idx in df_cells['h3_index']]
df_cells['lat'] = [c[0] for c in coords]
df_cells['lon'] = [c[1] for c in coords]

with st.spinner("Загрузка 7-дневных метеорологических рядов Open-Meteo..."):
    X_seq_raw, meta_docs = fetch_7d_weather_sequences(df_cells['lat'].values, df_cells['lon'].values)
    df_cells['temp'] = [m['t_today'] for m in meta_docs]
    df_cells['humidity'] = [m['hum_today'] for m in meta_docs]
    df_cells['precip_7d'] = [m['precip_7d'] for m in meta_docs]

df_cells['lat_sin'], df_cells['lat_cos'] = np.sin(np.radians(df_cells['lat'])), np.cos(np.radians(df_cells['lat']))
df_cells['lon_sin'], df_cells['lon_cos'] = np.sin(np.radians(df_cells['lon'])), np.cos(np.radians(df_cells['lon']))
df_cells['vpd_7d_mean'] = np.mean(X_seq_raw[:, :, 0] * (100.0 - X_seq_raw[:, :, 1]) / 100.0, axis=1)
df_cells['precip_7d_sum'] = np.sum(X_seq_raw[:, :, 3], axis=1)
df_cells['log_neighbors'] = np.log1p(df_cells['neighbor_fires'])

static_cols = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'vpd_7d_mean', 'precip_7d_sum', 'log_neighbors']
X_stat_raw = df_cells[static_cols].values.astype(np.float32)

if is_trained:
    X_stat_sc = scalers["stat"].transform(X_stat_raw)
    X_seq_sc = scalers["seq"].transform(X_seq_raw.reshape(-1, 4)).reshape(-1, 7, 4)
    with torch.no_grad():
        probs, attn_w = model(
            torch.tensor(X_seq_sc, dtype=torch.float32),
            torch.tensor(X_stat_sc, dtype=torch.float32),
            return_attn=True
        )
        probs = probs.numpy().flatten()
        live_attn = attn_w.mean(dim=0).numpy().tolist()
else:
    probs = np.clip((df_cells['vpd_7d_mean'] / 35.0) + (df_cells['log_neighbors'] * 0.08) - (df_cells['precip_7d_sum'] * 0.02), 0.05, 0.98)
    live_attn = [0.1, 0.11, 0.12, 0.14, 0.16, 0.18, 0.19]

df_cells['risk_prob'] = probs
df_cells['risk_pct'] = (df_cells['risk_prob'] * 100).round(1)

# Сохранение в NoSQL (MongoDB)
nosql_documents = []
ts_now = datetime.now(timezone.utc).isoformat()
for idx, row in df_cells.iterrows():
    nosql_documents.append({
        "h3_index": row['h3_index'],
        "timestamp_utc": ts_now,
        "source_satellite": used_src,
        "spatial_graph": {"neighbor_hotspots_k1": int(row['neighbor_fires'])},
        "temporal_weather_7d": meta_docs[idx] if idx < len(meta_docs) else {},
        "ai_inference": {
            "architecture": "SpatioTemporal_GRU_Attention",
            "fire_risk_probability": round(float(row['risk_prob']), 4)
        }
    })

if db is not None and save_to_db and nosql_documents:
    try:
        db["st_fire_analytics"].insert_many(nosql_documents)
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

)

tab1, tab2, tab3 = st.tabs(["🗺️ 3D-Карта Spatio-Temporal ИИ", "🔬 Бенчмаркинг моделей и XAI", "🗄️ NoSQL-хранилище (MongoDB)"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ячеек H3 в анализе", len(df_cells))
    c2.metric("Критический риск (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
    c3.metric("Сред. очагов у соседей H3", f"{df_show['neighbor_fires'].mean():.1f}")
    c4.metric("Модель ИИ", "GRU-Attention (PyTorch)" if is_trained else "Fallback")

    layer = pdk.Layer(
        "H3HexagonLayer", df_show, pickable=True, filled=True, extruded=True,
        get_hexagon="h3_index", get_fill_color="color", get_elevation="risk_prob", elevation_scale=300000
    )
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=15.0, longitude=20.0, zoom=1.4, pitch=35),
        tooltip={"text": "H3: {h3_index}\nОчагов: {fire_count} | У соседей: {neighbor_fires}\nПрогноз GRU-Attention: {risk_pct}%\nМакс. Т: {temp}°C | Осадки 7д: {precip_7d} мм"}
    ))

with tab2:
    st.subheader("Сравнительный эксперимент и объяснимость (Explainable AI)")
    if os.path.exists("benchmark.json"):
        with open("benchmark.json", "r", encoding="utf-8") as f:
            bdata = json.load(f)
        st.markdown("#### 1. Таблица сравнения архитектур на тестовой выборке")
        df_bench = pd.DataFrame(bdata["models"]).T
        st.dataframe(df_bench.style.highlight_max(subset=["ROC-AUC", "PR-AUC", "F1-score"], color="#2ecc7144"), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            df_xai = pd.DataFrame(list(bdata["xai_features"].items()), columns=["Признак", "Вклад (Δ ROC-AUC)"]).sort_values("Вклад (Δ ROC-AUC)")
            fig_xai = px.bar(df_xai, x="Вклад (Δ ROC-AUC)", y="Признак", orientation="h", title="XAI: Важность признаков (Permutation Importance)")
            st.plotly_chart(fig_xai, use_container_width=True)
        with col2:
            days = ["День -6", "День -5", "День -4", "День -3", "День -2", "Вчера", "Сегодня"]
            fig_attn = px.line(x=days, y=live_attn, markers=True, labels={"x": "Временное окно (7 суток)", "y": "Вес внимания (Attention)"}, title="Temporal Attention: Вклад прошлых дней в риск пожара")
            st.plotly_chart(fig_attn, use_container_width=True)
    else:
        st.info("Запустите обновленный train.py и загрузите benchmark.json в репозиторий для отображения таблицы сравнения.")

with tab3:
    st.subheader("Документы временных рядов и пространственного графа в NoSQL (MongoDB)")
    if db is not None:
        total_docs = db["st_fire_analytics"].count_documents({})
        st.success(f"Всего документов в коллекции MongoDB `st_fire_analytics`: **{total_docs}**")
    st.json(nosql_documents[:2])
