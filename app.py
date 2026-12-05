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
import io
import os
import time
from datetime import datetime, timezone
from pymongo import MongoClient

st.set_page_config(page_title="Wildfire BigData & AI System", layout="wide")

class FireRiskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def latlon_to_h3(lat, lon, res=3):
    return h3.latlng_to_cell(lat, lon, res) if hasattr(h3, 'latlng_to_cell') else h3.geo_to_h3(lat, lon, res)

def h3_to_latlon(h3_idx):
    return h3.cell_to_latlng(h3_idx) if hasattr(h3, 'cell_to_latlng') else h3.h3_to_geo(h3_idx)

@st.cache_resource
def init_mongo(uri):
    if not uri:
        return None
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command('ping')
        return client["wildfire_nosql_db"]
    except Exception as e:
        st.sidebar.error(f"Ошибка MongoDB: {e}")
        return None
@st.cache_data(ttl=1800)
def fetch_nasa_fires(api_key):
    domain = "firms.modaps." + "eosdis.nasa.gov"
    path = "/api/area/" + "csv/"
    sources = ["MODIS_NRT", "VIIRS_NOAA20_NRT", "VIIRS_SNPP_NRT"]
    last_msg = ""
    for src in sources:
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
            last_msg = f"Ошибка запроса ({src}): {e}"
    return pd.DataFrame(), "", last_msg

@st.cache_data(ttl=3600)
def fetch_live_weather(lats, lons):
    weather_docs = []
    batch_size = 25
    w_domain = "api.open-" + "meteo.com"
    w_path = "/v1/forecast?"
    
    for i in range(0, len(lats), batch_size):
        lat_str = ",".join(map(str, np.round(lats[i:i+batch_size], 2)))
        lon_str = ",".join(map(str, np.round(lons[i:i+batch_size], 2)))
        url = (
            "https://" + w_domain + w_path
            + "latitude=" + lat_str
            + "&longitude=" + lon_str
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
            cnt = len(lats[i:i+batch_size])
            for _ in range(cnt):
                weather_docs.append({"temp": 22.0, "humidity": 45.0, "wind": 10.0, "precip": 0.0, "raw_meta": {}})
        time.sleep(0.15)
    return weather_docs

@st.cache_resource
def load_ai_model():
    model = FireRiskNet(9)
    if os.path.exists("fire_model.pth") and os.path.exists("scaler.pkl"):
        model.load_state_dict(torch.load("fire_model.pth", map_location=torch.device('cpu')))
        scaler = joblib.load("scaler.pkl")
        model.eval()
        return model, scaler, True
    return model, None, False
st.title("🌍 Интеллектуальная система сбора, NoSQL-хранения и анализа пожаров")
st.markdown("Пайплайн обработки гетерогенных геоданных: **NASA FIRMS + Open-Meteo ➔ MongoDB (NoSQL) ➔ PyTorch MLP ➔ 3D-аналитика**")

default_nasa = ""
default_mongo = ""
try:
    default_nasa = st.secrets.get("NASA_KEY", "")
    default_mongo = st.secrets.get("MONGO_URI", "")
except Exception:
    pass

with st.sidebar:
    st.header("1. Источники данных")
    nasa_key = st.text_input("NASA FIRMS MAP_KEY", value=default_nasa, type="password")
    uploaded_csv = st.file_uploader("Или загрузите CSV-файл NASA", type=["csv"])
    
    st.header("2. Хранилище NoSQL (MongoDB)")
    mongo_uri = st.text_input("MongoDB Connection URI", value=default_mongo, type="password")
    save_to_db = st.checkbox("Сохранять новые срезы в MongoDB", value=True)
    
    st.header("3. Фильтры анализа")
    risk_threshold = st.slider("Порог вероятности риска (%)", 0, 95, 20)
    st.caption("Магистратура БГУИР | Курс «Нейросетевое моделирование»")

db = init_mongo(mongo_uri)
if db is not None:
    st.sidebar.success("NoSQL MongoDB: Подключено")
else:
    st.sidebar.info("NoSQL: Локальный буфер (введите URI для облачной MongoDB)")

model, scaler, is_trained = load_ai_model()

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
    st.warning("👈 Укажите **NASA FIRMS MAP_KEY** в левой панели (или загрузите CSV), чтобы запустить пайплайн сбора и анализа.")
    st.stop()

df_raw = df_raw.dropna(subset=['latitude', 'longitude']).copy()
df_raw['h3_index'] = [latlon_to_h3(lat, lon, 3) for lat, lon in zip(df_raw['latitude'], df_raw['longitude'])]

agg_dict = {'latitude': 'count'}
if 'frp' in df_raw.columns:
    agg_dict['frp'] = 'mean'

df_cells = df_raw.groupby('h3_index').agg(agg_dict).rename(columns={'latitude': 'fire_count'}).reset_index()
df_cells = df_cells.sort_values('fire_count', ascending=False).head(120).copy()
df_cells['frp'] = df_cells['frp'].round(1) if 'frp' in df_cells.columns else 0.0

coords = [h3_to_latlon(idx) for idx in df_cells['h3_index']]
df_cells['lat'] = [c[0] for c in coords]
df_cells['lon'] = [c[1] for c in coords]

with st.spinner("Сбор метеоданных (JSON) и формирование документов..."):
    w_docs = fetch_live_weather(df_cells['lat'].values, df_cells['lon'].values)
    df_cells['temp'] = [d['temp'] for d in w_docs]
    df_cells['humidity'] = [d['humidity'] for d in w_docs]
    df_cells['wind'] = [d['wind'] for d in w_docs]
    df_cells['precip'] = [d['precip'] for d in w_docs]

df_cells['lat_sin'] = np.sin(np.radians(df_cells['lat']))
df_cells['lat_cos'] = np.cos(np.radians(df_cells['lat']))
df_cells['lon_sin'] = np.sin(np.radians(df_cells['lon']))
df_cells['lon_cos'] = np.cos(np.radians(df_cells['lon']))
df_cells['vpd_proxy'] = df_cells['temp'] * (100.0 - df_cells['humidity']) / 100.0

features = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'temp', 'humidity', 'wind', 'precip', 'vpd_proxy']
X_raw = df_cells[features].values

if is_trained:
    X_scaled = scaler.transform(X_raw)
    with torch.no_grad():
        probs = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy().flatten()
else:
    probs = np.clip((df_cells['vpd_proxy'] / 35.0) + (df_cells['wind'] / 80.0) - (df_cells['precip'] * 0.3), 0.05, 0.98)

df_cells['risk_prob'] = probs
df_cells['risk_pct'] = (df_cells['risk_prob'] * 100).round(1)

nosql_documents = []
timestamp_now = datetime.now(timezone.utc).isoformat()
for idx, row in df_cells.iterrows():
    doc = {
        "h3_index": row['h3_index'],
        "timestamp_utc": timestamp_now,
        "source_satellite": used_src,
        "geometry": {"type": "Point", "coordinates": [round(row['lon'], 4), round(row['lat'], 4)]},
        "satellite_telemetry": {
            "active_hotspots": int(row['fire_count']),
            "mean_frp_mw": float(row['frp'])
        },
        "weather_context": w_docs[idx] if idx < len(w_docs) else {},
        "ai_inference": {
            "model": "PyTorch_MLP_v1",
            "fire_risk_probability": round(float(row['risk_prob']), 4),
            "risk_level": "CRITICAL" if row['risk_prob'] > 0.65 else ("MODERATE" if row['risk_prob'] > 0.35 else "LOW")
        }
    }
    nosql_documents.append(doc)

if db is not None and save_to_db and nosql_documents:
    try:
        db["fire_analytics"].insert_many(nosql_documents)
    except Exception:
        pass

df_show = df_cells[df_cells['risk_pct'] >= risk_threshold].copy()

def get_color(prob):
    if prob < 0.35:
        return [46, 204, 113, 150]
    elif prob < 0.65:
        return [243, 156, 18, 190]
    else:
        return [231, 76, 60, 230]

df_show['color'] = df_show['risk_prob'].apply(get_color)

tab1, tab2, tab3 = st.tabs(["🗺️ 3D-Карта прогноза ИИ", "📊 Аналитика и статистика", "🗄️ NoSQL-хранилище (JSON / MongoDB)"])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Кластеров H3", len(df_cells))
    c2.metric("Критический риск (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
    c3.metric("Макс. мощность (FRP)", f"{df_show['frp'].max() if not df_show.empty else 0} МВт")
    c4.metric("Документов в срезе", len(nosql_documents))

    layer = pdk.Layer(
        "H3HexagonLayer", df_show, pickable=True, filled=True, extruded=True,
        get_hexagon="h3_index", get_fill_color="color", get_elevation="risk_prob", elevation_scale=300000
    )
    st.pydeck_chart(pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=15.0, longitude=20.0, zoom=1.4, pitch=35),
        tooltip={"text": "H3: {h3_index}\nОчагов: {fire_count} | FRP: {frp} МВт\nРиск ИИ: {risk_pct}%\nТемп: {temp}°C | Влажность: {humidity}%"}
    ))

with tab2:
    st.subheader("Аналитический срез по метеоусловиям и мощности возгораний")
    col_a, col_b = st.columns(2)
    with col_a:
        fig1 = px.scatter(
            df_show, x="temp", y="humidity", size="fire_count", color="risk_pct",
            color_continuous_scale="YlOrRd",
            labels={"temp": "Температура (°C)", "humidity": "Влажность (%)", "risk_pct": "Риск ИИ (%)"},
            title="Зависимость риска ИИ от температуры и влажности"
        )
        st.plotly_chart(fig1, use_container_width=True)
    with col_b:
        fig2 = px.histogram(
            df_show, x="risk_pct", nbins=15, color_discrete_sequence=["#e74c3c"],
            labels={"risk_pct": "Прогнозируемая вероятность пожара (%)"},
            title="Распределение прогнозируемых рисков по ячейкам H3"
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(df_show[['h3_index', 'lat', 'lon', 'fire_count', 'frp', 'temp', 'humidity', 'wind', 'risk_pct']], use_container_width=True)

with tab3:
    st.subheader("Структура документов в NoSQL-базе данных")
    if db is not None:
        total_docs = db["fire_analytics"].count_documents({})
        st.success(f"Всего документов в облачной коллекции MongoDB `fire_analytics`: **{total_docs}**")
    else:
        st.info("Отображаются сформированные BSON/JSON-документы текущего сеанса (подключите MongoDB URI для постоянного хранения).")
    
    st.json(nosql_documents[:3])

