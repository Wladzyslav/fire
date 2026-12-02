import pandas as pd
import numpy as np
import requests
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score
import joblib
import io
import os
import time

# Ключ берется из переменной окружения или вводится при запуске (чтобы не светить в GitHub)
NASA_MAP_KEY = os.environ.get("NASA_KEY", "")
if not NASA_MAP_KEY:
    NASA_MAP_KEY = input("Введите ваш NASA FIRMS MAP_KEY: ").strip()

print("1. Загрузка реальных спутниковых данных NASA FIRMS (VIIRS Global 7d)...")
nasa_url = "https://nasa.gov" + NASA_MAP_KEY + "/VIIRS_SNPP_NRT/world/7"
resp_nasa = requests.get(nasa_url, timeout=30)
resp_nasa.raise_for_status()
df_fires = pd.read_csv(io.StringIO(resp_nasa.text))

# Берем реальные подтвержденные очаги (high/nominal confidence) и делаем сэмпл 400 точек
df_fires = df_fires[df_fires['confidence'].isin(['h', 'n'])].sample(n=min(400, len(df_fires)), random_state=42)
df_pos = pd.DataFrame({'lat': df_fires['latitude'].values, 'lon': df_fires['longitude'].values, 'target': 1})

# Генерируем фоновые точки суши без пожаров (Класс 0)
np.random.seed(42)
df_neg = pd.DataFrame({
    'lat': np.random.uniform(-45, 70, 400),
    'lon': np.random.uniform(-140, 160, 400),
    'target': 0
})

df = pd.concat([df_pos, df_neg], ignore_index=True)
print(f"Сформирован реальный датасет: {len(df_pos)} реальных пожаров NASA + {len(df_neg)} фоновых точек.")

print("2. Загрузка реальной погоды (Open-Meteo API) для каждой точки...")
temps, hums, winds, precips = [], [], [], []
for i in range(0, len(df), 50):
    lat_str = ",".join(map(str, np.round(df['lat'].values[i:i+50], 2)))
    lon_str = ",".join(map(str, np.round(df['lon'].values[i:i+50], 2)))
    url = (
        "https://open-meteo.com"
        + lat_str
        + "&longitude="
        + lon_str
        + "&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
    )
    resp = requests.get(url, timeout=15).json()
    if isinstance(resp, dict):
        resp = [resp]
    for item in resp:
        curr = item.get('current', {})
        temps.append(curr.get('temperature_2m', 20.0))
        hums.append(curr.get('relative_humidity_2m', 50.0))
        winds.append(curr.get('wind_speed_10m', 10.0))
        precips.append(curr.get('precipitation', 0.0))
    time.sleep(0.2)

df['temp'], df['humidity'], df['wind'], df['precip'] = temps, hums, winds, precips
df['lat_sin'], df['lat_cos'] = np.sin(np.radians(df['lat'])), np.cos(np.radians(df['lat']))
df['lon_sin'], df['lon_cos'] = np.sin(np.radians(df['lon'])), np.cos(np.radians(df['lon']))
df['vpd_proxy'] = df['temp'] * (100.0 - df['humidity']) / 100.0

features = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'temp', 'humidity', 'wind', 'precip', 'vpd_proxy']
X_train, X_test, y_train, y_test = train_test_split(
    df[features].values, df['target'].values, test_size=0.2, random_state=42, stratify=df['target']
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

class FireRiskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

model = FireRiskNet(len(features))
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
criterion = nn.BCELoss()
loader = DataLoader(
    TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)),
    batch_size=32, shuffle=True, drop_last=True
)

for _ in range(40):
    model.train()
    for bx, by in loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy().flatten()

print(f"Метрики на реальных данных NASA -> ROC-AUC: {roc_auc_score(y_test, preds):.4f} | F1: {f1_score(y_test, (preds > 0.5).astype(int)):.4f}")

torch.save(model.state_dict(), "fire_model.pth")
joblib.dump(scaler, "scaler.pkl")
print("Веса fire_model.pth и scaler.pkl успешно сохранены!")
