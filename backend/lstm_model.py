# backend/lstm_model.py

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def get_metrics(y_true, y_pred, name):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2   = r2_score(y_true, y_pred)
    mask = y_true > 5
    mape = (abs(y_true[mask] - y_pred[mask]) / y_true[mask]).mean() * 100
    return {"Model": name, "MAE": round(mae,2), "RMSE": round(rmse,2),
            "R2": round(r2,4), "MAPE": round(mape,1)}

class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout)
        self.fc1  = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc1(out[:, -1, :])
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze()

def train_lstm(train_path="data/train_data.csv", test_path="data/test_data.csv",
               model_path="models/lstm_model.pkl"):

    print("\n🧠 LSTM Model Training (PyTorch)")
    print("="*50)

    print("📦 Loading data...")
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    print(f"   Train: {len(train_df):,} | Test: {len(test_df):,}")

    # Encode zones
    le = LabelEncoder()
    all_zones = pd.concat([train_df["Zone"], test_df["Zone"]])
    le.fit(all_zones)
    train_df["zone_enc"] = le.transform(train_df["Zone"])
    test_df["zone_enc"]  = le.transform(test_df["Zone"])

    features = [
        "zone_enc", "hour", "day_of_week", "month",
        "is_weekend", "is_holiday", "is_event", "is_rush_hour",
        "temperature", "precipitation", "wind_speed"
    ]

    X_train = train_df[features].values.astype(np.float32)
    y_train = train_df["demand"].values.astype(np.float32)
    X_test  = test_df[features].values.astype(np.float32)
    y_test  = test_df["demand"].values.astype(np.float32)

    # Scale
    print("⚙️  Scaling features...")
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    # Reshape for LSTM [samples, timesteps, features]
    X_train_t = torch.tensor(X_train_scaled.reshape(-1, 1, len(features)))
    y_train_t = torch.tensor(y_train)
    X_test_t  = torch.tensor(X_test_scaled.reshape(-1, 1, len(features)))

    # DataLoader
    dataset    = TensorDataset(X_train_t, y_train_t)
    dataloader = DataLoader(dataset, batch_size=512, shuffle=True)

    # Model
    print("🏗️  Building LSTM model...")
    model     = LSTMModel(input_size=len(features))
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # Train
    print("🚀 Training LSTM (20 epochs)...")
    model.train()
    best_loss = float('inf')
    patience  = 0

    for epoch in range(20):
        total_loss = 0
        for X_batch, y_batch in dataloader:
            optimizer.zero_grad()
            preds = model(X_batch)
            loss  = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"   Epoch {epoch+1:02d}/20 | Loss: {avg_loss:.2f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience  = 0
            best_weights = model.state_dict().copy()
        else:
            patience += 1
            if patience >= 4:
                print(f"   Early stopping at epoch {epoch+1}")
                break

    # Load best weights
    model.load_state_dict(best_weights)

    # Evaluate
    print("\n📊 Evaluating on test data (Sep–Dec 2023)...")
    model.eval()
    with torch.no_grad():
        preds = model(X_test_t).numpy()
    preds = np.maximum(0, preds)

    metrics = get_metrics(y_test, preds, "LSTM")
    print(f"\n📈 LSTM Results:")
    print(f"   R²   : {metrics['R2']}")
    print(f"   MAE  : {metrics['MAE']} rides")
    print(f"   RMSE : {metrics['RMSE']} rides")
    print(f"   MAPE : {metrics['MAPE']}%")

    # Save
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump({
        "model_state": best_weights,
        "scaler":      scaler,
        "label_encoder": le,
        "features":    features,
        "metrics":     metrics
    }, model_path)

    # Update comparison table
    comparison_path = "data/model_comparison.csv"
    if os.path.exists(comparison_path):
        comp_df = pd.read_csv(comparison_path)
        comp_df = comp_df[comp_df["Model"] != "LSTM"]
        comp_df = pd.concat([comp_df, pd.DataFrame([metrics])], ignore_index=True)
        comp_df.to_csv(comparison_path, index=False)

        print(f"\n{'='*70}")
        print("   📊 FINAL MODEL COMPARISON TABLE")
        print(f"{'='*70}")
        print(f"\n   {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'MAPE':>8}")
        print("   " + "-"*58)
        for _, row in comp_df.iterrows():
            best = "  ⬅ BEST" if row["R2"] == comp_df["R2"].max() else ""
            print(f"   {row['Model']:<25} {row['MAE']:>8} {row['RMSE']:>8} {row['R2']:>8} {row['MAPE']:>7}%{best}")
        print(f"{'='*70}")

    print(f"\n✅ LSTM model saved to {model_path}")
    return metrics

if __name__ == "__main__":
    train_lstm()