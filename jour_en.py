
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using: {device} — {torch.cuda.get_device_name(0)}")

EPOCHS = 6


df = pd.read_csv(r'E:\Final_DL\Goemotions\data\full_dataset\goemotions_1.csv')



df.drop(columns=[
    'id', 'author', 'subreddit', 'link_id',
    'parent_id', 'created_utc', 'rater_id',
    'example_very_unclear'
], inplace=True)

emotion_cols = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism',
    'pride', 'realization', 'relief', 'remorse', 'sadness',
    'surprise', 'neutral'
]

zero_label_rows = df[df[emotion_cols].sum(axis=1) == 0].index
df.drop(zero_label_rows, inplace=True)

X = df['text']
y = df[emotion_cols]

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

#----Pos weights-----
total_samples = len(y)
label_counts  = y.sum(axis=0).values
pos_weights   = torch.tensor(
    (total_samples - label_counts) / label_counts,
    dtype=torch.float32
).to(device)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape} | Test: {X_test.shape}")


tokenizer  = BertTokenizer.from_pretrained('bert-base-uncased')
max_length = 256


class EmotionDataset(Dataset):
    def __init__(self, texts, labels):
        self.texts  = texts.values
        self.labels = labels.values.astype(np.float32)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = tokenizer(
            str(self.texts[index]),
            max_length = max_length,
            padding    = 'max_length',
            truncation = True,
            return_tensors = 'pt'
        )
        return {
            'input_ids':      encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels':         torch.tensor(self.labels[index], dtype=torch.float)
        }

BATCH_SIZE    = 16
train_dataset = EmotionDataset(X_train, y_train)
test_dataset  = EmotionDataset(X_test,  y_test)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)
print("Dataset ready!")


model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels    = 28,
    problem_type  = "multi_label_classification"
)
model.to(device)

optimizer    = AdamW(model.parameters(), lr=2e-5)
total_steps  = len(train_loader) * EPOCHS
scheduler    = torch.optim.lr_scheduler.LinearLR(
    optimizer,
    start_factor = 1e-3,
    end_factor   = 1.0,
    total_iters  = int(0.1 * total_steps)
)
#---loss functin----
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weights)


best_val_loss    = float('inf')
best_model_state = None

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0
    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    for batch in tqdm(train_loader, desc="Training"):
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(
            input_ids      = input_ids,
            attention_mask = attention_mask
        )
        loss = loss_fn(outputs.logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        train_loss += loss.item()

    avg_train_loss = train_loss / len(train_loader)
    print(f"Avg train loss: {avg_train_loss:.4f}")

    # validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Validating"):
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)
            outputs = model(
                input_ids      = input_ids,
                attention_mask = attention_mask
            )
            val_loss += loss_fn(outputs.logits, labels).item()

    avg_val_loss = val_loss / len(test_loader)
    print(f"Avg val loss: {avg_val_loss:.4f}")

    # save best
    if avg_val_loss < best_val_loss:
        best_val_loss    = avg_val_loss
        best_model_state = model.state_dict().copy()
        print("Best model saved")

# load best
model.load_state_dict(best_model_state)

# ----- Evaluation -------
print("\nStarted evaluation...")
model.eval()
all_preds  = []
all_labels = []

with torch.no_grad():
    for batch in test_loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        outputs = model(
            input_ids      = input_ids,
            attention_mask = attention_mask
        )
        probs = torch.sigmoid(outputs.logits)
        preds = (probs >= 0.3).cpu().numpy()
        all_preds.append(preds)
        all_labels.append(labels.cpu().numpy())

y_true = np.vstack(all_labels)
y_pred = np.vstack(all_preds)

micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

print(f"\nMicro F1: {micro_f1:.4f}")
print(f"Macro F1: {macro_f1:.4f}")


model.save_pretrained("emotion_model2")
tokenizer.save_pretrained("emotion_model2")
print("Model saved!")