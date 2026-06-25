import torch
import faiss
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import BertTokenizer, BertForSequenceClassification

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

embedder   = SentenceTransformer('all-MiniLM-L6-v2')
tokenizer  = BertTokenizer.from_pretrained('emotion_model')
bert_model = BertForSequenceClassification.from_pretrained('emotion_model')
bert_model.to(device)
bert_model.eval()

emotion_cols = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness', 'optimism',
    'pride', 'realization', 'relief', 'remorse', 'sadness',
    'surprise', 'neutral'
]


def predict_emotion(text):
    inputs = tokenizer(
        text,
        return_tensors = 'pt',   
        truncation     = True,
        padding        = True,
        max_length     = 256
    ).to(device)

    with torch.no_grad():
        outputs = bert_model(**inputs)
        probs   = torch.sigmoid(outputs.logits).squeeze(0).cpu().numpy()

    return dict(zip(emotion_cols, probs.tolist()))

# ----- Mood score from emotion predictions -------
def calculate_mood_score(emotion_predictions):
    positive_emotions   = ['joy', 'love', 'gratitude', 'optimism',
                           'relief', 'pride', 'amusement', 'admiration']
    negative_emotions   = ['sadness', 'grief', 'fear', 'remorse',
                           'disappointment', 'nervousness']
    distressed_emotions = ['anger', 'disgust', 'embarrassment',
                           'annoyance', 'disapproval']

    positive_score   = sum(emotion_predictions.get(e, 0) for e in positive_emotions)
    negative_score   = sum(emotion_predictions.get(e, 0) for e in negative_emotions)
    distressed_score = sum(emotion_predictions.get(e, 0) for e in distressed_emotions)

    if positive_score > 0.6:   return 5
    elif positive_score > 0.4: return 4
    elif negative_score < 0.3 and distressed_score < 0.3: return 3
    elif negative_score > 0.5 or distressed_score > 0.5:  return 1
    else: return 2


def get_user_paths(user_id):
    base = f"faiss_store/user_{user_id}"
    return {
        "index":    f"{base}/journal.index",
        "metadata": f"{base}/metadata.json",
        "dir":      base
    }


def index_exists(user_id):
    paths = get_user_paths(user_id)
    return os.path.exists(paths["index"])

# Load index 
def load_index(user_id):
    paths = get_user_paths(user_id)
    index = faiss.read_index(paths["index"])
    with open(paths["metadata"], "r") as f:
        metadata = json.load(f)
    return index, metadata

#Save index 
def save_index(user_id, index, metadata):
    paths = get_user_paths(user_id)
    faiss.write_index(index, paths["index"])
    with open(paths["metadata"], "w") as f:
        json.dump(metadata, f, indent=2)

#  Create empty index 
def create_empty_index(user_id):
    paths = get_user_paths(user_id)
    os.makedirs(paths["dir"], exist_ok=True)
    dimension = 384
    index     = faiss.IndexFlatIP(dimension)
    faiss.write_index(index, paths["index"])
    with open(paths["metadata"], "w") as f:
        json.dump([], f)
    print(f"Empty FAISS index created for user {user_id}!")

#Add journal entry 
def add_jourrnal_entry(user_id, day, date, text, what_helped=""):
    paths = get_user_paths(user_id)
    if not os.path.exists(paths["index"]):
        create_empty_index(user_id)

    # BERT emotion detection
    emotion_preds = predict_emotion(text)
    mood_score    = calculate_mood_score(emotion_preds)
    dominant      = max(emotion_preds, key=emotion_preds.get)

    # top 6 emotions for display
    top_6 = dict(
        sorted(emotion_preds.items(), key=lambda x: x[1], reverse=True)[:6]
    )

    print(f"\nBERT detected:")
    print(f"  Mood score:       {mood_score}/5")
    print(f"  Dominant emotion: {dominant}")
    for em, sc in list(top_6.items())[:3]:
        print(f"  {em}: {round(sc*100, 1)}%")

    # FAISS embedding
    embedding = embedder.encode([text]).astype('float32')
    faiss.normalize_L2(embedding)

    index, metadata = load_index(user_id)
    index.add(embedding)

    metadata.append({
        "day":              day,
        "date":             date,
        "text":             text,
        "mood_score":       mood_score,
        "is_flagged":       mood_score <= 2,
        "dominant_emotion": dominant,
        "emotion_probs":    top_6,       # ← store full emotion probs
        "what_helped":      what_helped,
        "recovery_days":    None,
        "check_in_done":    False
    })

    save_index(user_id, index, metadata)
    print(f"\nDay {day} entry saved.")
    return mood_score, dominant

# Update recovery info 
def update_recovery(user_id, day, what_helped, recovery_days):
    index, metadata = load_index(user_id)

    for entry in metadata:
        if entry["day"] == day:
            entry["what_helped"]   = what_helped
            entry["recovery_days"] = recovery_days
            entry["check_in_done"] = True
            break

    save_index(user_id, index, metadata)
    print(f"Day {day} recovery info updated.")

# Memory reflection 

def reflect(user_id, today_text, top_k=3):
    emotion_preds = predict_emotion(today_text)
    mood_score    = calculate_mood_score(emotion_preds)
    if mood_score <= 2:
        print("\n⚠️ Low mood detected.")
    elif mood_score == 3:
        print("\n🙂 Mood appears stable.")
    else:
        print("\n😊 Mood appears positive.")


    if mood_score >=3:
        print("\n✨ You seem to be doing well today. Keep it up!")
        return []

    if not index_exists(user_id):
        print("\n🌱 This is one of your first entries.")
        print("We don't have enough history yet, but your emotions will be tracked over time.")
        return [{
            "recovered_in": None,
            "what_helped": "No past history available yet. Keep journaling so personalized reflections can be generated."
        }]

    index, metadata = load_index(user_id) 

    if index.ntotal == 0:
        print("\n🌱 No previous journal history found.")

        return [{
            "recovered_in": None,
            "what_helped": "No past history available yet. Keep journaling so personalized reflections can be generated."
        }]


    
    query_embedding = embedder.encode([today_text]).astype('float32')
    faiss.normalize_L2(query_embedding)

    k = min(top_k + 2, index.ntotal)
    scores, indices = index.search(query_embedding, k)

    print("\n💭 Memory Reflection")
    print("=" * 50)

    reflections = []
    shown       = 0

    for score, idx in zip(scores[0], indices[0]):
        if idx >= len(metadata):
            continue

        entry = metadata[idx]

        if entry["text"] == today_text:
            continue

        if entry["mood_score"] > 2:
            continue

        if entry.get("what_helped") and entry.get("recovery_days") is not None:
            print(f"  ✨ You have felt this way before —")
            print(f"     Recovered in {entry['recovery_days']} day(s)")
            print(f"     What helped: {entry['what_helped']}\n")

            reflections.append({
                "recovered_in": entry["recovery_days"],
                "what_helped":  entry["what_helped"]
            })
            shown += 1

        if shown >= top_k:
            break

    if shown == 0:
        print("  🌱 You are stronger than you think.\n")
        reflections.append({
            "recovered_in": None,
            "what_helped":  "Every difficult day has passed before. You are stronger than you think."
        })

    return reflections

# ---- Get mood history for LSTM -----
def get_mood_history_faiss(user_id, last_n=7):
    if not index_exists(user_id):
        return []
    try:
        _, metadata = load_index(user_id)
        recent = metadata[-last_n:] if len(metadata) >= last_n else metadata
        return [
            {
                'mood_score':      e['mood_score'] / 5.0,
                'emotion_joy':     e.get('emotion_probs', {}).get('joy', 0.3),
                'emotion_sadness': e.get('emotion_probs', {}).get('sadness', 0.2),
                'emotion_anger':   e.get('emotion_probs', {}).get('anger', 0.1),
                'emotion_fear':    e.get('emotion_probs', {}).get('fear', 0.1),
                'combined_risk':   0.8 if e['is_flagged'] else 0.3
            }
            for e in recent
        ]
    except:
        return []
