import pandas as pd
import numpy as np
import requests
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import time

np.random.seed(42)
fire_zones = [
    (-10.0, 22.0, 60), (-12.0, -55.0, 60), (60.0, 105.0, 50),
    (-25.0, 135.0, 50), (38.0, -120.0, 40), (40.0, 22.0, 40)
]
lats_1, lons_1 = [], []
for lat_c, lon_c, cnt in fire_zones:
    lats_1.extend(np.random.normal(lat_c, 4.0, cnt))
    lons_1.extend(np.random.normal(lon_c, 6.0, cnt))

lats_0 = np.random.uniform(-50, 70, 400)
lons_0 = np.random.uniform(-160, 170, 400)

df = pd.concat([
    pd.DataFrame({'lat': lats_1, 'lon': lons_1, 'target': 1}),
    pd.DataFrame({'lat': lats_0, 'lon': lons_0, 'target': 0})
], ignore_index=True)

temps, hums, winds, precips = [], [], [], []
for i in range(0, len(df), 50):
    lat_str = ",".join(map(str, np.round(df['lat'].values[i:i+50], 2)))
    lon_str = ",".join(map(str, np.round(df['lon'].values[i:i+50], 2)))
    url = f"https://open-meteo.com{lat_str}&longitude={lon_str}&current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation"
    try:
        resp = requests.get(url, timeout=15).json()
        if isinstance(resp, dict): resp = [resp]
        for item in resp:
            curr = item.get('current', {})
            temps.append(curr.get('temperature_2m', 20.0))
            hums.append(curr.get('relative_humidity_2m', 50.0))
            winds.append(curr.get('wind_speed_10m', 10.0))
            precips.append(curr.get('precipitation', 0.0))
    except Exception:
        cnt = len(df['lat'].values[i:i+50])
        temps.extend([20.0]*cnt); hums.extend([50.0]*cnt); winds.extend([10.0]*cnt); precips.extend([0.0]*cnt)
    time.sleep(0.2)

df['temp'], df['humidity'], df['wind'], df['precip'] = temps, hums, winds, precips
df['lat_sin'], df['lat_cos'] = np.sin(np.radians(df['lat'])), np.cos(np.radians(df['lat']))
df['lon_sin'], df['lon_cos'] = np.sin(np.radians(df['lon'])), np.cos(np.radians(df['lon']))
df['vpd_proxy'] = df['temp'] * (100.0 - df['humidity']) / 100.0

features = ['lat_sin', 'lat_cos', 'lon_sin', 'lon_cos', 'temp', 'humidity', 'wind', 'precip', 'vpd_proxy']
X_train, _, y_train, _ = train_test_split(df[features].values, df['target'].values, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

class FireRiskNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(),
            nn.Linear(32, 1), nn.Sigmoid()
        )
    def forward(self, x): return self.net(x)

model = FireRiskNet(len(features))
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
criterion = nn.BCELoss()
loader = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)), batch_size=32, shuffle=True, drop_last=True)

for _ in range(35):
    for bx, by in loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

torch.save(model.state_dict(), "fire_model.pth")
joblib.dump(scaler, "scaler.pkl")
print("Модель успешно обучена и сохранена!")
