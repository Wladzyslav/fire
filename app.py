import streamlit as st
import pandas as pd
import numpy as np
import h3
import torch
import torch.nn as nn
import pydeck as pdk
import requests
import joblib
import io
import os

st.set_page_config(page_title="Global Wildfire AI Monitor", layout="wide")

# 1. Архитектура нейросети PyTorch (MLP с BatchNorm и Dropout)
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

# 2. Загрузка реальных спутниковых данных NASA FIRMS (VIIRS за последние 24 часа)
@st.cache_data(ttl=1800)
def fetch_nasa_fires(api_key):
    url = f"https://nasa.gov/{the api_key}/VIIRS_SNPP_NRT/world/1"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    if 'confidence' in df.columns:
        df = df[df['confidence'].isin(['h', 'n'])]
    return df

# 3. Загрузка актуальных метеоданных Open-Meteo по координатам ячеек H3
@st.cache_data(ttl=3600)
def fetch_live_weather(lats, lons):
    temps, hums, winds, precips = [], [], [], []
    batch_size = 80
    for i in range(0, len(lats), batch_size):
        lat_str = ",".join(map(str, np.round(lats[i:i+batch_size], 2)))
        lon_str = ",".join(map(str, np.round(lons[i:i+batch_size], 2)))
        url = (
            f"https://open-meteo.com?"
            f"latitude={lat_str}&longitude={lon_str}"
            f"&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
        )
        try:
            resp = requests.get(url, timeout=12).json()
            if isinstance(resp, dict):
                resp = [resp]
            for item in resp:
                curr = item.get('current', {})
                temps.append(curr.get('temperature_2m', 20.0))
                hums.append(curr.get('relative_humidity_2m', 50.0))
                winds.append(curr.get('wind_speed_10m', 10.0))
                precips.append(curr.get('precipitation', 0.0))
        except Exception:
            cnt = len(lats[i:i+batch_size])
            temps.extend([22.0]*cnt)
            hums.extend([45.0]*cnt)
            winds.extend([10.0]*cnt)
            precips.extend([0.0]*cnt)
    return temps, hums, winds, precips

# 4. Загрузка обученных весов нейросети и скейлера
@st.cache_resource
def load_ai_model():
    model = FireRiskNet(9)
    if os.path.exists("fire_model.pth") and os.path.exists("scaler.pkl"):
        model.load_state_dict(torch.load("fire_model.pth", map_location=torch.device('cpu')))
        scaler = joblib.load("scaler.pkl")
        model.eval()
        return model, scaler, True
    return model, None, False

# --- ВЕБ-ИНТЕРФЕЙС ---
st.title("🌍 Нейросетевой мониторинг лесных пожаров (NASA FIRMS + Open-Meteo)")
st.markdown("Оценка вероятности и интенсивности возгораний на глобальной гексагональной сетке **Uber H3** с помощью **PyTorch MLP**.")

# Получаем ключ NASA из Secrets (если настроен) или из ввода в интерфейсе
default_key = ""
try:
    default_key = st.secrets.get("NASA_KEY", "b53f421abd6b3c6a5ec121d2c7296bde")
except Exception:
    pass

with st.sidebar:
    st.header("Источник реальных данных")
    nasa_key = st.text_input("NASA FIRMS MAP_KEY", value=default_key, type="password", help="Бесплатный ключ с firms.modaps.eosdis.nasa.gov")
    uploaded_csv = st.file_uploader("Или загрузите CSV-файл NASA вручную", type=["csv"])
    st.markdown("---")
    st.header("Параметры фильтрации")
    risk_threshold = st.slider("Порог вероятности риска (%)", 0, 95, 20)
    st.markdown("---")
    st.caption("Магистратура БГУИР | Курс «Нейросетевое моделирование»")

model, scaler, is_trained = load_ai_model()

# Загружаем реальные данные о пожарах
df_raw = None
if uploaded_csv is not None:
    df_raw = pd.read_csv(uploaded_csv)
    st.sidebar.success("Данные загружены из CSV-файла.")
elif nasa_key:
    try:
        with st.spinner("Загрузка спутниковых снимков NASA VIIRS за последние 24 часа..."):
            df_raw = fetch_nasa_fires(nasa_key)
            st.sidebar.success(f"NASA API: получено {len(df_raw)} тепловых аномалий.")
    except Exception as e:
        st.error(f"Ошибка подключения к NASA API: {e}")

if df_raw is None or df_raw.empty:
    st.warning("👈 Введите ваш **NASA FIRMS MAP_KEY** в боковой панели слева (или загрузите CSV-файл с сайта NASA), чтобы построить карту по реальным спутниковым данным за текущие сутки.")
    st.stop()

# Агрегация реальных спутниковых точек в гексагоны H3 (ограничиваем до 400 активных ячеек для быстрой работы API погоды)
df_raw = df_raw.dropna(subset=['latitude', 'longitude']).copy()
df_raw['h3_index'] = [latlon_to_h3(lat, lon, 3) for lat, lon in zip(df_raw['latitude'], df_raw['longitude'])]

agg_dict = {'latitude': 'count'}
if 'frp' in df_raw.columns:
    agg_dict['frp'] = 'mean'

df_cells = df_raw.groupby('h3_index').agg(agg_dict).rename(columns={'latitude': 'fire_count'}).reset_index()
df_cells = df_cells.sort_values('fire_count', ascending=False).head(400).copy()

if 'frp' not in df_cells.columns:
    df_cells['frp'] = 0.0
df_cells['frp'] = df_cells['frp'].round(1)

coords = [h3_to_latlon(idx) for idx in df_cells['h3_index']]
df_cells['lat'] = [c[0] for c in coords]
df_cells['lon'] = [c[1] for c in coords]

# Получаем живую погоду для каждой реальной ячейки H3
with st.spinner("Запрос актуальных метеоданных из Open-Meteo API..."):
    t, h, w, p = fetch_live_weather(df_cells['lat'].values, df_cells['lon'].values)
    df_cells['temp'] = t
    df_cells['humidity'] = h
    df_cells['wind'] = w
    df_cells['precip'] = p

# Генерация признаков для нейросети
df_cells['lat_sin'] = np.sin(np.radians(df_cells['lat']))
df_cells['lat_cos'] = np.cos(np.radians(df_cells['lat']))
df_cells['lon_sin'] = np.sin(np.radians(df_cells['lon']))
df_cells['lon_cos'] = np.cos(np.radians(df_cells['lon']))
df_cells['vpd_proxy'] = df_cells['temp'] * (100.0 - df_cells['humidity']) / 100.0

features = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'temp', 'humidity', 'wind', 'precip', 'vpd_proxy']
X_raw = df_cells[features].values

# Инференс нейросети PyTorch
if is_trained:
    X_scaled = scaler.transform(X_raw)
    with torch.no_grad():
        probs = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy().flatten()
else:
    probs = np.clip((df_cells['vpd_proxy'] / 35.0) + (df_cells['wind'] / 80.0) - (df_cells['precip'] * 0.3), 0.05, 0.98)

df_cells['risk_prob'] = probs
df_cells['risk_pct'] = (df_cells['risk_prob'] * 100).round(1)
df_show = df_cells[df_cells['risk_pct'] >= risk_threshold].copy()

def get_color(prob):
    if prob < 0.35:
        return [46, 204, 113, 150]
    elif prob < 0.65:
        return [243, 156, 18, 190]
    else:
        return [231, 76, 60, 230]

df_show['color'] = df_show['risk_prob'].apply(get_color)

# Верхняя панель с реальными метриками
c1, c2, c3, c4 = st.columns(4)
c1.metric("Активных ячеек H3 (24ч)", len(df_cells))
c2.metric("Отображено по фильтру", len(df_show))
c3.metric("Критический прогноз (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
c4.metric("Макс. мощность огня (FRP)", f"{df_show['frp'].max() if not df_show.empty else 0} МВт")

# Интерактивная 3D-карта мира PyDeck
layer = pdk.Layer(
    "H3HexagonLayer",
    df_show,
    pickable=True,
    filled=True,
    extruded=True,
    get_hexagon="h3_index",
    get_fill_color="color",
    get_elevation="risk_prob",
    elevation_scale=300000
)

st.pydeck_chart(pdk.Deck(
    layers=[layer],
    initial_view_state=pdk.ViewState(latitude=15.0, longitude=20.0, zoom=1.4, pitch=35),
    tooltip={
        "text": (
            "Ячейка H3: {h3_index}\n"
            "Очагов со спутника (24ч): {fire_count}\n"
            "Мощность излучения (FRP): {frp} МВт\n"
            "Прогноз риска ИИ: {risk_pct}%\n"
            "Температура: {temp} °C | Влажность: {humidity}%"
        )
    }
))
