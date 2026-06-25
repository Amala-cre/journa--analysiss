
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using: {device}")


df = pd.read_csv(r'E:\Final_DL\lstm_journal_dataset.csv')
print(f"Dataset: {df.shape}")
print(f"Profiles: {df['profile'].value_counts().to_dict()}")


features = [
    'mood_score',
    'emotion_joy',
    'emotion_sadness',
    'emotion_anger',
    'emotion_fear',
    'combined_risk'
]
target = 'down_day_next'

print(f"\nFeatures used: {features}")


scaler       = StandardScaler()
df[features] = scaler.fit_transform(df[features])
joblib.dump(scaler, 'lstm_scaler.pkl')
print("Scaler saved!")

# Build sequences per user 
WINDOW = 7

X_all = []
y_all = []

for user_id in df['user_id'].unique():
    user_df = df[df['user_id'] == user_id].sort_values('day_index').reset_index(drop=True)

    for i in range(len(user_df) - WINDOW):
        window = user_df[features].iloc[i:i+WINDOW].values
        label  = user_df[target].iloc[i+WINDOW]
        X_all.append(window)
        y_all.append(label)

X_all = np.array(X_all, dtype=np.float32)
y_all = np.array(y_all, dtype=np.float32)

print(f"\nX shape: {X_all.shape}")
print(f"y shape: {y_all.shape}")
print(f"Down days: {int(y_all.sum())} / {len(y_all)}")


X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all,
    test_size  = 0.2,
    random_state = 42,
    stratify   = y_all
)

print(f"\nTrain: {X_train.shape}")
print(f"Test:  {X_test.shape}")


class MoodDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

BATCH_SIZE    = 32
train_dataset = MoodDataset(X_train, y_train)
test_dataset  = MoodDataset(X_test,  y_test)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print("\nDataset ready!")

# LSTM model 
class DepressionLSTM(nn.Module):
    def __init__(self, input_size=6, hidden_size=64,
                 num_layers=2, dropout=0.3):
        super(DepressionLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout
        )
        self.fc1     = nn.Linear(hidden_size, 32)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.fc2     = nn.Linear(32, 1)
        

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last        = lstm_out[:, -1, :]
        x = self.fc1(last)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x.squeeze(1)

model = DepressionLSTM(input_size=len(features)).to(device)
print(model)

pos_weight = torch.tensor([
    (y_train == 0).sum() / (y_train == 1).sum()
], dtype=torch.float32).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)


EPOCHS           = 15
best_val_loss    = float('inf')
best_model_state = None

for epoch in range(EPOCHS):
    # training
    model.train()
    train_loss = 0

    for X_batch, y_batch in tqdm(train_loader,
                                  desc=f"Epoch {epoch+1}/{EPOCHS}"):
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss    = criterion(outputs, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        train_loss += loss.item()

    avg_train = train_loss / len(train_loader)

    # validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            outputs = model(X_batch)
            loss    = criterion(outputs, y_batch)
            val_loss += loss.item()

    avg_val = val_loss / len(test_loader)
    print(f"Epoch {epoch+1:2d} — train: {avg_train:.4f} | val: {avg_val:.4f}")

    # save best
    if avg_val < best_val_loss:
        best_val_loss    = avg_val
        best_model_state = model.state_dict().copy()
        print(f"           Best model saved!")

# load best
model.load_state_dict(best_model_state)
torch.save(model.state_dict(), 'lstm_model.pth')
print("\nModel saved!")


model.eval()
all_preds  = []
all_probs  = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device)
        outputs = model(X_batch)
        probs   = outputs.cpu().numpy()
        preds   = (probs >= 0.5).astype(int)
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(y_batch.numpy())

y_true = np.array(all_labels)
y_pred = np.array(all_preds)
y_prob = np.array(all_probs)

print("\nClassification Report:")
print(classification_report(
    y_true, y_pred,
    target_names=['Fine', 'Down Day'],
    zero_division=0
))

auc = roc_auc_score(y_true, y_prob)
print(f"ROC AUC: {auc:.4f}")

#Predict function
def predict_depression_chance(mood_history):
 
    scaler = joblib.load('lstm_scaler.pkl')

    # build feature matrix
    data = pd.DataFrame(mood_history)[features]

    # normalize
    data_scaled = scaler.transform(data)
    tensor      = torch.tensor(
        data_scaled, dtype=torch.float32
    ).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(tensor)

        prob = torch.sigmoid(logits).item()
    chance = round(prob * 100, 1)

    if chance <= 30:
        severity = "Low"
    elif chance <= 60:
        severity = "Medium"
    elif chance <= 80:
        severity = "High"
    else:
        severity = "Critical"

    return {
        "depression_chance": chance,
        "severity":          severity
    }

# Test prediction
# test_7_days = [
#     {'mood_score': 0.7, 'emotion_joy': 0.6,
#      'emotion_sadness': 0.1, 'emotion_anger': 0.1,
#      'emotion_fear': 0.1, 'combined_risk': 0.3},
#     {'mood_score': 0.6, 'emotion_joy': 0.5,
#      'emotion_sadness': 0.2, 'emotion_anger': 0.1,
#      'emotion_fear': 0.1, 'combined_risk': 0.4},
#     {'mood_score': 0.4, 'emotion_joy': 0.3,
#      'emotion_sadness': 0.4, 'emotion_anger': 0.2,
#      'emotion_fear': 0.2, 'combined_risk': 0.5},
#     {'mood_score': 0.3, 'emotion_joy': 0.2,
#      'emotion_sadness': 0.5, 'emotion_anger': 0.2,
#      'emotion_fear': 0.3, 'combined_risk': 0.6},
#     {'mood_score': 0.2, 'emotion_joy': 0.1,
#      'emotion_sadness': 0.7, 'emotion_anger': 0.3,
#      'emotion_fear': 0.4, 'combined_risk': 0.7},
#     {'mood_score': 0.2, 'emotion_joy': 0.1,
#      'emotion_sadness': 0.8, 'emotion_anger': 0.3,
#      'emotion_fear': 0.4, 'combined_risk': 0.8},
#     {'mood_score': 0.1, 'emotion_joy': 0.1,
#      'emotion_sadness': 0.9, 'emotion_anger': 0.3,
#      'emotion_fear': 0.5, 'combined_risk': 0.9},
# ]

# result = predict_depression_chance(test_7_days)
# print(f"\nTest — declining mood pattern:")
# print(f"  Depression chance: {result['depression_chance']}%")
# print(f"  Severity:          {result['severity']}")