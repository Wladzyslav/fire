import streamlit as st
import pandas as pd
import numpy as np
import h3
import torch
import torch.nn as nn
import pydeck as pdk
import requests
import joblib
import os

st.set_page_config(page_title="Global Wildfire AI Monitor", layout="wide")

class FireRiskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

def latlon_to_h3(lat, lon, res=3):
    return h3.latlng_to_cell(lat, lon, res) if hasattr(h3, 'latlng_to_cell') else h3.geo_to_h3(lat, lon, res)

def h3_to_latlon(h3_idx):
    return h3.cell_to_latlng(h3_idx) if hasattr(h3, 'cell_to_latlng') else h3.h3_to_geo(h3_idx)

@st.cache_data(ttl=3600)
def fetch_live_weather(lats, lons):
    temps, hums, winds, precips = [], [], [], []
    for i in range(0, len(lats), 80):
        lat_str = ",".join(map(str, np.round(lats[i:i+80], 2)))
        lon_str = ",".join(map(str, np.round(lons[i:i+80], 2)))
        url = f"https://open-meteo.com{lat_str}&longitude={lon_str}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
        try:
            resp = requests.get(url, timeout=10).json()
            if isinstance(resp, dict): resp = [resp]
            for item in resp:
                curr = item.get('current', {})
                temps.append(curr.get('temperature_2m', 20.0))
                hums.append(curr.get('relative_humidity_2m', 50.0))
                winds.append(curr.get('wind_speed_10m', 10.0))
                precips.append(curr.get('precipitation', 0.0))
        except Exception:
            cnt = len(lats[i:i+80])
            temps.extend([22.0]*cnt); hums.extend([45.0]*cnt); winds.extend([10.0]*cnt); precips.extend([0.0]*cnt)
    return temps, hums, winds, precips

@st.cache_resource
def load_ai_model():
    model = FireRiskNet(9)
    if os.path.exists("fire_model.pth") and os.path.exists("scaler.pkl"):
        model.load_state_dict(torch.load("fire_model.pth", map_location=torch.device('cpu')))
        scaler = joblib.load("scaler.pkl")
        model.eval()
        return model, scaler, True
    return model, None, False

st.title("🌍 Нейросетевая система прогнозирования лесных пожаров")
st.markdown("Анализ пространственно-метеорологических рисков на глобальной гексагональной сетке **Uber H3** (PyTorch + Open-Meteo).")

with st.sidebar:
    st.header("Управление моделью")
    risk_threshold = st.slider("Фильтр вероятности риска (%)", 0, 95, 25)
    uploaded_csv = st.file_uploader("Загрузить свежий CSV из NASA FIRMS", type=["csv"])
    st.markdown("---")
    st.caption("Магистратура БГУИР | Проект по курсу «Нейросетевое моделирование»")

model, scaler, is_trained = load_ai_model()

if uploaded_csv is not None:
    df_in = pd.read_csv(uploaded_csv)[['latitude', 'longitude']].dropna().head(350)
else:
    np.random.seed(101)
    lats = np.concatenate([np.random.uniform(-35, 65, 250), np.random.normal(53.5, 2.0, 20), np.random.normal(60.0, 5.0, 40), np.random.normal(-10.0, 5.0, 40)])
    lons = np.concatenate([np.random.uniform(-125, 145, 250), np.random.normal(28.0, 3.0, 20), np.random.normal(100.0, 15.0, 40), np.random.normal(-55.0, 10.0, 40)])
    df_in = pd.DataFrame({'latitude': lats, 'longitude': lons})

df_in['h3_index'] = [latlon_to_h3(lat, lon, 3) for lat, lon in zip(df_in['latitude'], df_in['longitude'])]
df_cells = df_in.drop_duplicates('h3_index').copy()
coords = [h3_to_latlon(idx) for idx in df_cells['h3_index']]
df_cells['lat'], df_cells['lon'] = [c[0] for c in coords], [c[1] for c in coords]

with st.spinner("Синхронизация с метеосерверами Open-Meteo..."):
    df_cells['temp'], df_cells['humidity'], df_cells['wind'], df_cells['precip'] = fetch_live_weather(df_cells['lat'].values, df_cells['lon'].values)

df_cells['lat_sin'], df_cells['lat_cos'] = np.sin(np.radians(df_cells['lat'])), np.cos(np.radians(df_cells['lat']))
df_cells['lon_sin'], df_cells['lon_cos'] = np.sin(np.radians(df_cells['lon'])), np.cos(np.radians(df_cells['lon']))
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
df_show = df_cells[df_cells['risk_pct'] >= risk_threshold].copy()

def get_color(prob):
    if prob < 0.35: return [46, 204, 113, 140]
    elif prob < 0.65: return [243, 156, 18, 180]
    else: return [231, 76, 60, 225]

df_show['color'] = df_show['risk_prob'].apply(get_color)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Оценено гексагонов H3", len(df_cells))
c2.metric("Отображено на карте", len(df_show))
c3.metric("Критический риск (>65%)", len(df_show[df_show['risk_prob'] > 0.65]))
c4.metric("Статус модели", "PyTorch Weights OK" if is_trained else "Heuristic Fallback")

layer = pdk.Layer("H3HexagonLayer", df_show, pickable=True, filled=True, extruded=True, get_hexagon="h3_index", get_fill_color="color", get_elevation="risk_prob", elevation_scale=280000)
st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=pdk.ViewState(latitude=25.0, longitude=20.0, zoom=1.5, pitch=35), tooltip={"text": "H3: {h3_index}\nРиск пожара: {risk_pct}%\nТемпература: {temp} °C\nВлажность: {humidity}%"}))
