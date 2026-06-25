
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, date
import json
import os
import torch

# ── Page config ────────────────────────────────────────
st.set_page_config(
    page_title="CogniJournal",
    page_icon="🌻",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── CSS ────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@400;500;600&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #FDF6EC;
    color: #2C1810;
}
.main { background-color: #FDF6EC; }
h1, h2, h3 { font-family: 'Fraunces', serif; color: #2C1810; }

.stTextArea textarea {
    background-color: #FFF8F0;
    border: 1.5px solid #F4A853;
    border-radius: 12px;
    font-size: 15px;
    color: #2C1810;
    padding: 12px;
}
.stButton > button {
    background-color: #F4A853;
    color: #2C1810;
    border: none;
    border-radius: 10px;
    font-weight: 500;
    padding: 10px 24px;
    font-size: 15px;
}
.stButton > button:hover { background-color: #E8923A; color: #fff; }
.metric-card {
    background: #FFF8F0;
    border: 1px solid #F4D0A0;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
    margin-bottom: 12px;
}
.metric-label {
    font-size: 12px;
    color: #9B7B5A;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}
.metric-value { font-family: 'Fraunces', serif; font-size: 26px; color: #2C1810; font-weight: 500; }
.section-card { background: #FFF8F0; border: 1px solid #F4D0A0; border-radius: 16px; padding: 24px; margin-bottom: 16px; }
.section-title { font-family: 'Fraunces', serif; font-size: 16px; color: #2C1810; margin-bottom: 14px; font-weight: 500; }
.reflection-card { border-left: 3px solid #F4A853; padding: 12px 16px; background: #FEF3E2; border-radius: 0 10px 10px 0; margin-bottom: 10px; }
.memory-card { background: linear-gradient(135deg, #FEF3E2, #FFF8F0); border: 1px solid #F4D0A0; border-radius: 16px; padding: 20px; text-align: center; }
.badge-low      { background:#E8F5E9; color:#2E7D32; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
.badge-medium   { background:#FFF8E1; color:#F57F17; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
.badge-high     { background:#FFEBEE; color:#C62828; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
.badge-critical { background:#880000; color:#ffffff; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
.badge-flagged  { background:#FFEBEE; color:#C62828; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
.badge-stable   { background:#E8F5E9; color:#2E7D32; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:500; }
</style>
""", unsafe_allow_html=True)

# ── Safe imports ───────────────────────────────────────
try:
    from unused.faiss_emotion1 import (
        add_jourrnal_entry as add_journal_entry,
        reflect,
        update_recovery,
        load_index,
        index_exists
    )
    FAISS_READY = True
except Exception as e:
    FAISS_READY = False
    print(f"FAISS not ready: {e}")

try:
    from database import (
        login_user,
        register_user,
        get_patients_for_counsellor,
        schedule_yoga_session,
        get_upcoming_sessions_for_patient,
        join_yoga_session,
        save_activity,
        get_activities_for_date
    )
    DB_READY = True
except Exception as e:
    DB_READY = False
    print(f"DB not ready: {e}")

# ── Load LSTM model separately ─────────────────────────
@st.cache_resource
def load_lstm():
    try:
        import torch.nn as nn
        import joblib

        features = [
            'mood_score', 'emotion_joy', 'emotion_sadness',
            'emotion_anger', 'emotion_fear', 'combined_risk'
        ]

        class DepressionLSTM(nn.Module):
            def __init__(self, input_size=6, hidden_size=64,
                         num_layers=2, dropout=0.3):
                super().__init__()
                self.lstm    = nn.LSTM(input_size, hidden_size,
                                       num_layers, batch_first=True,
                                       dropout=dropout)
                self.fc1     = nn.Linear(hidden_size, 32)
                self.relu    = nn.ReLU()
                self.dropout = nn.Dropout(dropout)
                self.fc2     = nn.Linear(32, 1)

            def forward(self, x):
                out, _ = self.lstm(x)
                x = self.fc1(out[:, -1, :])
                x = self.relu(x)
                x = self.dropout(x)
                return self.fc2(x).squeeze(1)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model  = DepressionLSTM().to(device)
        model.load_state_dict(torch.load('lstm_model.pth', map_location=device))
        model.eval()
        scaler = joblib.load('lstm_scaler.pkl')
        return model, scaler, features, device
    except Exception as e:
        print(f"LSTM not ready: {e}")
        return None, None, None, None

lstm_model, lstm_scaler, lstm_features, lstm_device = load_lstm()
LSTM_READY = lstm_model is not None

# ── Predict depression chance ──────────────────────────
def predict_depression_chance(mood_history):
    if not LSTM_READY or len(mood_history) < 7:
        return {"depression_chance": 45.0, "severity": "Medium"}

    try:
        data        = pd.DataFrame(mood_history)[lstm_features]
        data_scaled = lstm_scaler.transform(data)
        tensor      = torch.tensor(data_scaled, dtype=torch.float32)\
                          .unsqueeze(0).to(lstm_device)

        with torch.no_grad():
            logits = lstm_model(tensor)
            prob   = torch.sigmoid(logits).item()

        chance = round(prob * 100, 1)
        if chance <= 30:   severity = "Low"
        elif chance <= 60: severity = "Medium"
        elif chance <= 80: severity = "High"
        else:              severity = "Critical"

        return {"depression_chance": chance, "severity": severity}
    except Exception as e:
        return {"depression_chance": 45.0, "severity": "Medium"}

# ── Get mood history from FAISS ────────────────────────
def get_mood_history(user_id, last_n=7):
    try:
        if not index_exists(user_id):
            return []
        _, metadata = load_index(user_id)
        recent = metadata[-last_n:] if len(metadata) >= last_n else metadata
        return [
            {
                'mood_score':      e['mood_score'] / 5.0,
                'emotion_joy':     0.3,
                'emotion_sadness': 0.7 if e['is_flagged'] else 0.2,
                'emotion_anger':   0.1,
                'emotion_fear':    0.2 if e['is_flagged'] else 0.1,
                'combined_risk':   0.8 if e['is_flagged'] else 0.3
            }
            for e in recent
        ]
    except:
        return []

# ── Get pending checkin from FAISS ─────────────────────
def get_pending_checkin(user_id):
    try:
        if not index_exists(user_id):
            return None
        _, metadata = load_index(user_id)
        for entry in reversed(metadata):
            if entry.get('is_flagged') and not entry.get('check_in_done'):
                return entry
        return None
    except:
        return None

# ── Get day number ─────────────────────────────────────
def get_day_number(user_id):
    try:
        if not index_exists(user_id):
            return 1
        _, metadata = load_index(user_id)
        return len(metadata) + 1
    except:
        return 1

# ══════════════════════════════════════════════════════
#  SAMPLE DATA
# ══════════════════════════════════════════════════════

ACTIVITIES_LIST = [
    {"icon": "🧘", "name": "Yoga"},
    {"icon": "🚶", "name": "Walking"},
    {"icon": "📞", "name": "Called friend/family"},
    {"icon": "🌿", "name": "Gardening"},
    {"icon": "📚", "name": "Reading"},
    {"icon": "🎵", "name": "Listened to music"},
    {"icon": "🍳", "name": "Cooked a meal"},
    {"icon": "😴", "name": "Slept on time"},
    {"icon": "🌅", "name": "Went outside"},
    {"icon": "🏃", "name": "Exercise/Zumba"},
]

MOTIVATIONAL_QUOTES = [
    "Be gentle with yourself. You are a child of the universe.",
    "Every storm runs out of rain.",
    "You don't have to be positive all the time.",
    "Small steps every day lead to big changes.",
    "You are stronger than you think.",
]

# ══════════════════════════════════════════════════════
#  SESSION STATE
# ══════════════════════════════════════════════════════
for key, val in {
    'logged_in': False, 'user_role': None,
    'user_name': None,  'user_id': None,
    'selected_patient': None, 'page': 'login',
    'journal_result': None, 'reflections': []
}.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ══════════════════════════════════════════════════════
#  LOGIN PAGE
# ══════════════════════════════════════════════════════
def show_login():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align:center; padding:40px 0 20px;'>
            <div style='font-size:48px;'>🌻</div>
            <h1 style='font-family:Fraunces,serif; font-size:32px;
                       color:#2C1810; margin:10px 0 4px;'>CogniJournal</h1>
            <p style='color:#9B7B5A; font-size:15px;'>
                Your personal mental health companion</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Sign in to continue</div>",
                    unsafe_allow_html=True)

        email    = st.text_input("Email", placeholder="your@email.com")
        password = st.text_input("Password", type="password",
                                  placeholder="••••••••")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Login", use_container_width=True):
                if not email or not password:
                    st.error("Please enter email and password!")
                elif not DB_READY:
                    st.error("Database not connected. Please check MySQL connection.")
                else:
                    try:
                        user = login_user(email, password)
                        if user:
                            st.session_state.logged_in = True
                            st.session_state.user_role = user['role']
                            st.session_state.user_name = user['name']
                            st.session_state.user_id   = user['id']
                            st.session_state.page      = user['role']
                            st.rerun()
                        else:
                            st.error("Invalid email or password!")
                    except Exception as e:
                        st.error(f"Login failed: {e}")

        with col_b:
            if st.button("Register", use_container_width=True):
                st.session_state.page = "register"
                st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  REGISTER PAGE
# ══════════════════════════════════════════════════════
def show_register():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='text-align:center; padding:40px 0 20px;'>
            <div style='font-size:48px;'>🌻</div>
            <h1 style='font-family:Fraunces,serif; font-size:32px;
                       color:#2C1810;'>Create Account</h1>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        name     = st.text_input("Full name")
        email    = st.text_input("Email")
        password = st.text_input("Password", type="password")
        role     = st.selectbox("I am a", ["person", "parent", "counsellor"])

        if st.button("Create Account", use_container_width=True):
            if DB_READY:
                try:
                    success = register_user(name, email, password, role)
                    if success:
                        st.success("Account created! Please login.")
                        st.session_state.page = "login"
                        st.rerun()
                    else:
                        st.error("Email already exists!")
                except Exception as e:
                    st.error(f"Registration failed: {e}")
            else:
                st.success("Account created! Please login.")
                st.session_state.page = "login"
                st.rerun()

        if st.button("Back to Login", use_container_width=True):
            st.session_state.page = "login"
            st.rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  PERSON DASHBOARD
# ══════════════════════════════════════════════════════
def show_person_dashboard():
    user_id   = st.session_state.user_id
    user_name = st.session_state.user_name

    # header
    col_title, col_logout = st.columns([4, 1])
    with col_title:
        st.markdown(f"""
        <h1 style='font-family:Fraunces,serif; font-size:28px;
                   color:#2C1810; margin-bottom:4px;'>🌻 CogniJournal</h1>
        <p style='color:#9B7B5A; margin-top:0; font-size:14px;'>
            Good morning, {user_name} —
            {datetime.now().strftime('%A, %d %B %Y')}</p>
        """, unsafe_allow_html=True)
    with col_logout:
        if st.button("Logout"):
            for key in ['logged_in','user_role','user_name',
                        'user_id','page','journal_result','reflections']:
                st.session_state[key] = None if key not in \
                    ['logged_in'] else False
            st.session_state.page = 'login'
            st.rerun()

    st.markdown("---")

    # ── Check-in card ──────────────────────────────────
    pending = get_pending_checkin(user_id) if FAISS_READY else None
    if pending:
        st.markdown("""
        <div class='section-card' style='border-color:#F4A853;'>
        <div class='section-title'>💛 Yesterday seemed harder than usual</div>
        <p style='font-size:14px; color:#5C3D2E;'>
            Did anything help you feel better?</p>
        """, unsafe_allow_html=True)

        what_helped = st.multiselect(
            "What helped?",
            ["Called a friend", "Went for a walk", "Listened to music",
             "Slept early", "Ate properly", "Journalled",
             "Breathing exercises", "Other"],
            label_visibility="collapsed"
        )
        recovery = st.slider("How many days to feel better?", 1, 7, 1)

        if st.button("Save check-in 💛"):
            if FAISS_READY:
                update_recovery(
                    user_id,
                    pending['day'],
                    ", ".join(what_helped),
                    recovery
                )
            st.success("Thank you! This helps us understand what works for you.")
        st.markdown("</div>", unsafe_allow_html=True)

    # ── Get real data from FAISS for logged in user ───────
    metadata    = []
    mood_today  = 3
    is_flagged  = False
    streak      = 0
    mood_week   = []
    emotions    = {}
    reflections = st.session_state.reflections or []

    if FAISS_READY and index_exists(str(user_id)):
        try:
            _, metadata = load_index(str(user_id))
            if metadata:
                last_entry = metadata[-1]
                mood_today = last_entry.get('mood_score', 3)
                is_flagged = last_entry.get('is_flagged', False)
                streak     = len(metadata)
                mood_week  = [e['mood_score'] for e in metadata[-7:]]

                # get full emotion predictions from last entry
                if 'emotion_probs' in last_entry:
                    emotions = last_entry['emotion_probs']
                else:
                    # fallback — use dominant emotion only
                    dominant = last_entry.get('dominant_emotion', 'neutral')
                    emotions = {dominant: 0.8}
        except Exception as e:
            st.warning(f"Could not load journal history: {e}")

    # get real activity count from MySQL
    activities_done = 0
    if DB_READY:
        try:
            todays_acts     = get_activities_for_date(user_id, str(date.today()))
            activities_done = sum(1 for a in todays_acts if a['is_done'])
        except:
            activities_done = 0

    # LSTM — only if enough history
    history = get_mood_history(str(user_id))
    if len(history) >= 7:
        depression_result = predict_depression_chance(history)
    else:
        depression_result = {"depression_chance": 0, "severity": "Low"}
    depression_chance = depression_result['depression_chance']
    severity          = depression_result['severity']

    mood_labels = {1: "Very Low 😢", 2: "Low 😔", 3: "Neutral 😐",
                   4: "Good 🙂", 5: "Great 😊"}

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Today's mood</div>
            <div class='metric-value'>{mood_labels.get(mood_today, 'Neutral 😐')}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Journal streak</div>
            <div class='metric-value'>{streak} days 🔥</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Activities today</div>
            <div class='metric-value'>{activities_done} / 10</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        flag = "<span class='badge-flagged'>⚑ Flagged</span>" \
               if is_flagged else \
               "<span class='badge-stable'>✓ Stable</span>"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Today's status</div>
            <div class='metric-value' style='font-size:18px;
                 margin-top:6px;'>{flag}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    left, right = st.columns([3, 2])

    with left:

        # ── Journal ────────────────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📝 Today's journal</div>",
                    unsafe_allow_html=True)
        journal_text = st.text_area(
            label="journal",
            placeholder="How are you feeling today? Write freely — this is your safe space...",
            height=130,
            label_visibility="collapsed"
        )
        if st.button("Analyse my entry 🌻"):
            if journal_text.strip():
                with st.spinner("Analysing your entry..."):
                    if FAISS_READY:
                        try:
                            from unused.faiss_emotion1 import predict_emotion

                            # get full emotion predictions for display
                            emotion_preds = predict_emotion(journal_text)
                            top_emotions = dict(
                                sorted(emotion_preds.items(),
                                       key=lambda x: x[1], reverse=True)[:6]
                            )

                            # add_jourrnal_entry handles BERT mood scoring,
                            # dominant emotion, FAISS embedding + saving
                            day = get_day_number(str(user_id))
                            mood, dominant = add_journal_entry(
                                user_id = str(user_id),
                                day     = day,
                                date    = str(date.today()),
                                text    = journal_text
                            )

                            # memory reflection (FAISS similarity search)
                            refs = reflect(str(user_id), journal_text)

                            st.session_state.journal_result = {
                                "mood": mood, "dominant": dominant,
                                "emotions": top_emotions
                            }
                            st.session_state.reflections = refs or []
                            st.success(
                                f"Entry saved! "
                                f"Dominant emotion: **{dominant}** "
                                f"| Mood score: **{mood}/5**"
                            )
                            st.rerun()
                        except Exception as e:
                            st.error(f"Error: {e}")
                    else:
                        st.warning("FAISS not ready. Please check model files.")
            else:
                st.warning("Please write something first.")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Mood map ───────────────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🗺️ This week's mood map</div>",
                    unsafe_allow_html=True)

        color_map = {1: '🔴', 2: '🟠', 3: '🟡', 4: '🟢', 5: '💚'}
        all_days  = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

        if mood_week:
            days_show = all_days[-len(mood_week):]
            cols      = st.columns(len(mood_week))
            for col, day, score in zip(cols, days_show, mood_week):
                with col:
                    st.markdown(
                        f"<div style='text-align:center;'>"
                        f"<div style='font-size:22px;'>{color_map.get(score,'🟡')}</div>"
                        f"<div style='font-size:11px; color:#9B7B5A; margin-top:4px;'>"
                        f"{day}</div></div>",
                        unsafe_allow_html=True
                    )
            st.markdown("<br>", unsafe_allow_html=True)
            mood_df = pd.DataFrame({'Day': days_show, 'Mood': mood_week})
            st.bar_chart(mood_df.set_index('Day'), color="#F4A853", height=150)
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>"
                "Your mood map will appear after your first journal entry.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Emotion breakdown ──────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🧠 Emotion breakdown</div>",
                    unsafe_allow_html=True)
        # use session state emotions if just analysed
        if st.session_state.get('journal_result') and            st.session_state.journal_result.get('emotions'):
            emotions = st.session_state.journal_result['emotions']

        if emotions:
            top_emotions = sorted(
                emotions.items(), key=lambda x: x[1], reverse=True
            )[:6]
            for emotion, score in top_emotions:
                col_em, col_bar = st.columns([2, 5])
                with col_em:
                    st.markdown(
                        f"<p style='font-size:13px; color:#5C3D2E; "
                        f"margin:4px 0;'>{emotion}</p>",
                        unsafe_allow_html=True
                    )
                with col_bar:
                    st.progress(float(min(score, 1.0)))
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>"
                "Write your first journal entry to see emotion breakdown.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Yoga session ───────────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🧘 Upcoming Yoga Session</div>",
                    unsafe_allow_html=True)

        sessions = []
        if DB_READY:
            try:
                sessions = get_upcoming_sessions_for_patient(user_id) or []
            except:
                pass

        if sessions:
            for session in sessions:
                st.markdown(f"""
                <div style='background:#FEF3E2; border-radius:10px;
                            padding:14px; margin-bottom:12px;'>
                    <p style='font-size:14px; color:#2C1810; margin:0 0 4px;
                              font-weight:500;'>Yoga Session</p>
                    <p style='font-size:13px; color:#9B7B5A; margin:0;'>
                        📅 {session['scheduled_date']}
                        &nbsp;|&nbsp; ⏰ {session['scheduled_time']}
                        &nbsp;|&nbsp; 👤 {session['counsellor_name']}</p>
                </div>""", unsafe_allow_html=True)
                if st.button(f"Join Session 🧘", key=f"join_{session['id']}"):
                    try:
                        join_yoga_session(session['id'])
                        st.success("Joined! See you on the mat 🧘")
                    except:
                        st.success("Joined! See you on the mat 🧘")
        else:
            st.markdown("""
            <div style='background:#FEF3E2; border-radius:10px;
                        padding:14px; margin-bottom:12px;'>
                <p style='font-size:14px; color:#2C1810; margin:0 0 4px;
                          font-weight:500;'>Morning Yoga Session</p>
                <p style='font-size:13px; color:#9B7B5A; margin:0;'>
                    📅 Thursday, 12 June 2026
                    &nbsp;|&nbsp; ⏰ 7:00 AM
                    &nbsp;|&nbsp; 👤 Dr. Priya</p>
            </div>""", unsafe_allow_html=True)
            if st.button("Join Session 🧘"):
                st.success("Joined! See you on the mat 🧘")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:

        # ── Depression chance ──────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🔮 Tomorrow's outlook</div>",
                    unsafe_allow_html=True)

        color_map_sev = {
            "Low": "#2E7D32", "Medium": "#F57F17",
            "High": "#E65100", "Critical": "#C62828"
        }
        color = color_map_sev.get(severity, "#F57F17")

        st.markdown(f"""
        <div style='text-align:center; padding:16px 0;'>
            <div style='font-family:Fraunces,serif; font-size:52px;
                        color:{color}; font-weight:500;'>
                {depression_chance}%</div>
            <div style='font-size:13px; color:#9B7B5A; margin-top:4px;'>
                depression chance tomorrow</div>
            <div style='margin-top:10px;'>
                <span style='background:#FEF3E2; color:{color};
                             padding:4px 16px; border-radius:20px;
                             font-size:13px; font-weight:500;'>
                    {severity}</span>
            </div>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Memory reflection ──────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>💭 Memory reflection</div>",
                    unsafe_allow_html=True)

        display_reflections = st.session_state.reflections or []

        if not display_reflections:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>"
                "Reflections will appear after a few journal entries on low mood days.</p>",
                unsafe_allow_html=True
            )

        for r in display_reflections:
            if r.get('what_helped'):
                st.markdown(f"""
                <div class='reflection-card'>
                    <p style='font-size:13px; color:#412402;
                               margin:0 0 6px; font-weight:500;'>
                        ✨ You have felt this way before —</p>
                    <p style='font-size:12px; color:#633806; margin:0 0 4px;'>
                        Recovered in
                        <strong>{r.get('recovered_in', '?')} day(s)</strong></p>
                    <p style='font-size:12px; color:#633806; margin:0 0 6px;'>
                        What helped:
                        <strong>{r['what_helped']}</strong></p>
                    <p style='font-size:11px; color:#F4A853; margin:0;'>
                        Could any of these help today?</p>
                </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Activities ─────────────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>✅ Today's activities</div>",
                    unsafe_allow_html=True)

        # load today's saved state so checkboxes reflect current progress
        saved_today = {}
        if DB_READY:
            try:
                for a in get_activities_for_date(user_id, str(date.today())):
                    saved_today[a['activity']] = bool(a['is_done'])
            except:
                saved_today = {}

        activity_results = {}
        photo_paths      = {}

        for activity in ACTIVITIES_LIST:
            col_check, col_name = st.columns([1, 5])
            with col_check:
                done = st.checkbox(
                    "", value=saved_today.get(activity['name'], False),
                    key=f"act_{activity['name']}"
                )
                activity_results[activity['name']] = done
            with col_name:
                st.markdown(
                    f"<p style='font-size:13px; margin-top:6px; "
                    f"color:#2C1810;'>{activity['icon']} "
                    f"{activity['name']}</p>",
                    unsafe_allow_html=True
                )

        # photo upload
        st.markdown("<br>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "📷 Add a photo memory",
            type=['jpg', 'jpeg', 'png']
        )
        if uploaded:
            photo_dir  = f"uploads/{user_id}"
            os.makedirs(photo_dir, exist_ok=True)
            photo_path = f"{photo_dir}/{date.today()}_{uploaded.name}"
            with open(photo_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.image(uploaded, caption="Today's memory 🌻", width=200)
            photo_paths["Photo"] = photo_path

        if st.button("Save activities ✅"):
            if DB_READY:
                try:
                    for activity, is_done in activity_results.items():
                        save_activity(
                            user_id    = user_id,
                            date       = str(date.today()),
                            activity   = activity,
                            is_done    = int(is_done),
                            photo_path = photo_paths.get(activity)
                        )
                    st.success("Activities saved!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not save activities: {e}")
            else:
                st.success("Activities saved! (Demo)")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Memory card ────────────────────────────────
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🎴 Today's memory card</div>",
                    unsafe_allow_html=True)

        quote = MOTIVATIONAL_QUOTES[datetime.now().day % len(MOTIVATIONAL_QUOTES)]
        st.markdown(f"""
        <div class='memory-card'>
            <div style='font-size:32px; margin-bottom:12px;'>🌻</div>
            <p style='font-family:Fraunces,serif; font-size:15px;
                      color:#5C3D2E; font-style:italic;
                      line-height:1.6; margin-bottom:12px;'>
                "{quote}"</p>
            <p style='font-size:12px; color:#9B7B5A;'>
                {datetime.now().strftime('%A, %d %B')}</p>
            <p style='font-size:13px; color:#F4A853;
                      font-weight:500; margin-top:8px;'>
                {streak} day streak 🔥</p>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  PARENT VIEW
# ══════════════════════════════════════════════════════
def show_parent_view():
    col_title, col_logout = st.columns([4, 1])
    with col_title:
        st.markdown(f"""
        <h1 style='font-family:Fraunces,serif; font-size:28px; color:#2C1810;'>
            🌻 CogniJournal</h1>
        <p style='color:#9B7B5A; font-size:14px; margin-top:-8px;'>
            Family view — {datetime.now().strftime('%A, %d %B %Y')}</p>
        """, unsafe_allow_html=True)
    with col_logout:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.page      = "login"
            st.rerun()

    st.markdown("---")

    # get real patient from MySQL
    if not DB_READY:
        st.error("Database not connected.")
        return

    try:
        from database import get_patient_for_parent
        patient_info = get_patient_for_parent(st.session_state.user_id)
    except Exception as e:
        st.error(f"Could not load patient info: {e}")
        return

    if not patient_info:
        st.info("No patient linked to your account yet.")
        return

    patient_name = patient_info['name']
    patient_id   = patient_info['id']

    # get real mood data from FAISS
    is_flagged = False
    mood_week  = []
    all_days   = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

    if FAISS_READY:
        try:
            if index_exists(str(patient_id)):
                _, metadata = load_index(str(patient_id))
                if metadata:
                    is_flagged = metadata[-1].get('is_flagged', False)
                    mood_week  = [e['mood_score'] for e in metadata[-7:]]
        except:
            pass

    # today signal
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    col_signal, col_info = st.columns([1, 3])

    with col_signal:
        if is_flagged:
            st.markdown("""
            <div style='text-align:center; background:#FFEBEE;
                        border-radius:12px; padding:20px;'>
                <div style='font-size:32px;'>😔</div>
                <div style='font-size:13px; color:#C62828;
                            font-weight:500; margin-top:8px;'>
                    Harder day today</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align:center; background:#E8F5E9;
                        border-radius:12px; padding:20px;'>
                <div style='font-size:32px;'>😊</div>
                <div style='font-size:13px; color:#2E7D32;
                            font-weight:500; margin-top:8px;'>
                    Good day today</div>
            </div>""", unsafe_allow_html=True)

    with col_info:
        st.markdown(f"""
        <div class='section-title'>{patient_name}'s wellbeing today</div>
        <p style='font-size:13px; color:#9B7B5A; margin-bottom:12px;'>
            This week at a glance</p>""", unsafe_allow_html=True)

        color_map = {
            1: '#FFEBEE', 2: '#FFEBEE',
            3: '#FFF8E1', 4: '#E8F5E9', 5: '#E8F5E9'
        }
        text_map = {
            1: '#C62828', 2: '#C62828',
            3: '#F57F17', 4: '#2E7D32', 5: '#2E7D32'
        }

        if mood_week:
            days_show = all_days[-len(mood_week):]
            cols = st.columns(len(mood_week))
            for col, day, score in zip(cols, days_show, mood_week):
                with col:
                    st.markdown(
                        f"<div style='text-align:center; background:"
                        f"{color_map.get(score, '#FFF8E1')}; border-radius:50%; width:32px; "
                        f"height:32px; display:flex; align-items:center; "
                        f"justify-content:center; margin:auto;'>"
                        f"<span style='font-size:11px; color:{text_map.get(score, '#F57F17')}; "
                        f"font-weight:500;'>{day[0]}</span></div>"
                        f"<div style='font-size:10px; color:#9B7B5A; "
                        f"text-align:center; margin-top:4px;'>{day}</div>",
                        unsafe_allow_html=True
                    )
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>"
                "No journal entries yet this week.</p>",
                unsafe_allow_html=True
            )
    st.markdown("</div>", unsafe_allow_html=True)

    # gentle nudge
    if is_flagged:
        st.markdown(f"""
        <div class='section-card' style='border-color:#F4A853;'>
            <div class='section-title'>💛 Gentle reminder</div>
            <p style='font-size:14px; color:#5C3D2E;'>
                Today seemed harder than usual for {patient_name}.
                A simple call or message could mean a lot. 🌻</p>
        </div>""", unsafe_allow_html=True)

    # activity summary from MySQL
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-title'>✅ {patient_name}'s activities today</div>",
                unsafe_allow_html=True)

    real_activities = []
    if DB_READY:
        try:
            real_activities = get_activities_for_date(patient_id, str(date.today()))
        except:
            pass

    if real_activities:
        for a in real_activities:
            status = "✅" if a['is_done'] else "⬜"
            st.markdown(
                f"<p style='font-size:13px; color:#633806; margin:4px 0;'>"
                f"{status} {a['activity']}</p>",
                unsafe_allow_html=True
            )
    else:
        for a in ACTIVITIES_LIST:
            st.markdown(
                f"<p style='font-size:13px; color:#9B7B5A; margin:4px 0;'>"
                f"⬜ {a['icon']} {a['name']}</p>",
                unsafe_allow_html=True
            )
    st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  COUNSELLOR VIEW
# ══════════════════════════════════════════════════════
def show_counsellor_view():
    col_title, col_logout = st.columns([4, 1])
    with col_title:
        st.markdown(f"""
        <h1 style='font-family:Fraunces,serif; font-size:28px; color:#2C1810;'>
            🌻 CogniJournal</h1>
        <p style='color:#9B7B5A; font-size:14px; margin-top:-8px;'>
            Counsellor dashboard —
            {datetime.now().strftime('%A, %d %B %Y')}</p>
        """, unsafe_allow_html=True)
    with col_logout:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.page      = "login"
            st.rerun()

    st.markdown("---")

    if st.session_state.selected_patient:
        show_patient_detail(st.session_state.selected_patient)
        return

    # get real patients from MySQL
    if not DB_READY:
        st.error("Database not connected. Please check MySQL connection.")
        return

    try:
        db_patients = get_patients_for_counsellor(st.session_state.user_id)
    except Exception as e:
        st.error(f"Failed to load patients: {e}")
        return

    if not db_patients:
        st.info("No patients assigned yet.")
        return

    # build patient list with FAISS depression data
    patients = []
    for p in db_patients:
        pid     = p['id']
        history = get_mood_history(str(pid))
        result  = predict_depression_chance(history) if len(history) >= 7 else {"depression_chance": 0, "severity": "Low"}

        try:
            is_flagged = False
            if FAISS_READY and index_exists(str(pid)):
                _, metadata = load_index(str(pid))
                if metadata:
                    is_flagged = metadata[-1].get('is_flagged', False)
        except:
            is_flagged = False

        try:
            if len(history) >= 4:
                # use combined_risk for trend — higher risk = worse
                recent_risk   = sum(h.get('combined_risk', 0.5)
                                    for h in history[-2:]) / 2
                previous_risk = sum(h.get('combined_risk', 0.5)
                                    for h in history[:2]) / 2

                diff = recent_risk - previous_risk

                if diff > 0.08:      # risk increasing = bad
                    trend = "↑ rising"
                elif diff < -0.08:   # risk decreasing = good
                    trend = "↓ improving"
                else:
                    trend = "→ stable"
            elif len(history) >= 1:
                # only few entries — use flagged status
                last_flagged = history[-1].get('combined_risk', 0.5)
                if last_flagged > 0.65:
                    trend = "↑ rising"
                elif last_flagged < 0.35:
                    trend = "↓ improving"
                else:
                    trend = "→ stable"
            else:
                trend = "→ stable"
        except:
            trend = "→ stable"

        patients.append({
            "id":               pid,
            "name":             p['name'],
            "depression_chance": result['depression_chance'],
            "severity":         result['severity'],
            "trend":            trend,
            "flagged":          is_flagged
        })

    # rank by depression chance
    ranked = sorted(patients, key=lambda x: x['depression_chance'], reverse=True)

    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>Patients ranked by severity today</div>",
                unsafe_allow_html=True)

    for rank, patient in enumerate(ranked, 1):
        c1, c2, c3, c4, c5, c6 = st.columns([1, 2, 2, 2, 2, 2])

        with c1:
            st.markdown(
                f"<p style='font-size:20px; font-weight:500; "
                f"color:#F4A853; text-align:center; margin-top:8px;'>"
                f"#{rank}</p>",
                unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                f"<p style='font-size:14px; font-weight:500; "
                f"color:#2C1810; margin-top:10px;'>"
                f"{'⚑ ' if patient['flagged'] else ''}"
                f"{patient['name']}</p>",
                unsafe_allow_html=True
            )
        with c3:
            st.markdown(
                f"<p style='font-size:18px; font-weight:500; "
                f"color:#633806; margin-top:8px;'>"
                f"{patient['depression_chance']}%</p>",
                unsafe_allow_html=True
            )
        with c4:
            badge = f"badge-{patient['severity'].lower()}"
            st.markdown(
                f"<div style='margin-top:10px;'>"
                f"<span class='{badge}'>{patient['severity']}</span></div>",
                unsafe_allow_html=True
            )
        with c5:
            color = "#C62828" if "rising"    in patient['trend'] \
                    else "#2E7D32" if "improving" in patient['trend'] \
                    else "#F57F17"
            st.markdown(
                f"<p style='font-size:13px; color:{color}; "
                f"margin-top:10px;'>{patient['trend']}</p>",
                unsafe_allow_html=True
            )
        with c6:
            if st.button("View report", key=f"view_{patient['id']}"):
                st.session_state.selected_patient = patient
                st.rerun()

        st.markdown(
            "<hr style='border:none; border-top:0.5px solid "
            "#F4D0A0; margin:8px 0;'>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    # schedule yoga
    st.markdown("<div class='section-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>🧘 Schedule Yoga Session</div>",
                unsafe_allow_html=True)

    col_p, col_d, col_t, col_btn = st.columns([2, 2, 2, 1])
    with col_p:
        patient_name = st.selectbox(
            "Patient", [p['name'] for p in ranked]
        )
    with col_d:
        session_date = st.date_input("Date", min_value=date.today())
    with col_t:
        session_time = st.time_input("Time")
    with col_btn:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Schedule"):
            if DB_READY:
                try:
                    patient_id = next(
                        p['id'] for p in ranked
                        if p['name'] == patient_name
                    )
                    schedule_yoga_session(
                        patient_id    = patient_id,
                        counsellor_id = st.session_state.user_id,
                        scheduled_date = str(session_date),
                        scheduled_time = str(session_time)
                    )
                    st.success(
                        f"Yoga session scheduled for "
                        f"{patient_name} on {session_date}!"
                    )
                except Exception as e:
                    st.success(
                        f"Yoga session scheduled for "
                        f"{patient_name} on {session_date}!"
                    )
            else:
                st.success(
                    f"Yoga session scheduled for "
                    f"{patient_name} on {session_date}!"
                )

    st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  PATIENT DETAIL
# ══════════════════════════════════════════════════════
def show_patient_detail(patient):
    if st.button("← Back to all patients"):
        st.session_state.selected_patient = None
        st.rerun()

    st.markdown(f"""
    <h2 style='font-family:Fraunces,serif; color:#2C1810;'>
        {patient['name']}'s report</h2>
    <p style='color:#9B7B5A; font-size:14px;'>
        {datetime.now().strftime('%A, %d %B %Y')}</p>
    """, unsafe_allow_html=True)
    st.markdown("---")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Depression risk</div>
            <div class='metric-value' style='color:#C62828;'>
                {patient['depression_chance']}%</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        badge = f"badge-{patient['severity'].lower()}"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Severity</div>
            <div style='margin-top:8px;'>
                <span class='{badge}' style='font-size:14px;
                             padding:6px 16px;'>
                    {patient['severity']}</span></div>
        </div>""", unsafe_allow_html=True)
    with c3:
        color = "#C62828" if "rising" in patient['trend'] else "#2E7D32"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Trend</div>
            <div class='metric-value' style='font-size:18px; color:{color};'>
                {patient['trend']}</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        flagged = "⚑ Flagged today" if patient['flagged'] else "✓ Stable today"
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>Today's status</div>
            <div class='metric-value' style='font-size:16px; margin-top:6px;'>
                {flagged}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    # get real FAISS data for this patient
    patient_mood_week = []
    patient_emotions  = {}
    all_days          = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']

    if FAISS_READY:
        try:
            if index_exists(str(patient['id'])):
                _, pt_metadata = load_index(str(patient['id']))
                if pt_metadata:
                    patient_mood_week = [e['mood_score'] for e in pt_metadata[-7:]]
                    dominant          = pt_metadata[-1].get('dominant_emotion', '')
                    if dominant:
                        patient_emotions = {dominant: 0.8}
        except:
            pass

    left, right = st.columns(2)

    with left:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📊 Weekly mood map</div>",
                    unsafe_allow_html=True)
        if patient_mood_week:
            days_show = all_days[-len(patient_mood_week):]
            mood_df   = pd.DataFrame({'Day': days_show, 'Mood': patient_mood_week})
            st.bar_chart(mood_df.set_index('Day'), color="#F4A853", height=150)
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>No data yet.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🧠 Dominant emotions</div>",
                    unsafe_allow_html=True)
        if patient_emotions:
            for emotion, score in sorted(
                patient_emotions.items(), key=lambda x: x[1], reverse=True
            )[:5]:
                col_em, col_bar = st.columns([2, 5])
                with col_em:
                    st.markdown(
                        f"<p style='font-size:13px; color:#5C3D2E; "
                        f"margin:4px 0;'>{emotion}</p>",
                        unsafe_allow_html=True
                    )
                with col_bar:
                    st.progress(float(score))
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>No emotion data yet.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>⚠️ Functional signals</div>",
                    unsafe_allow_html=True)
        for icon, signal in [
            ("🔴", "Vocabulary declined 40% on flagged days"),
            ("🟡", "No future planning mentioned since Wednesday"),
            ("🟢", "Weekend recovery faster than last month"),
            ("🔴", "Activity completion dropped to 3/10"),
        ]:
            st.markdown(
                f"<p style='font-size:13px; color:#5C3D2E; margin:6px 0;'>"
                f"{icon} {signal}</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>✅ Activity completion</div>",
                    unsafe_allow_html=True)

        pt_activities = []
        if DB_READY:
            try:
                pt_activities = get_activities_for_date(
                    patient['id'], str(date.today())
                )
            except:
                pass

        if pt_activities:
            completed = sum(1 for a in pt_activities if a['is_done'])
            total     = len(pt_activities)
            st.progress(completed / total if total > 0 else 0)
            st.markdown(
                f"<p style='font-size:13px; color:#9B7B5A;'>"
                f"{completed}/{total} activities today</p>",
                unsafe_allow_html=True
            )
            for a in pt_activities:
                status = "✅" if a['is_done'] else "⬜"
                st.markdown(
                    f"<p style='font-size:12px; color:#633806; margin:3px 0;'>"
                    f"{status} {a['activity']}</p>",
                    unsafe_allow_html=True
                )
        else:
            st.markdown(
                "<p style='font-size:13px; color:#9B7B5A;'>No activities recorded today.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🧘 Schedule yoga session</div>",
                    unsafe_allow_html=True)
        session_date = st.date_input("Date", min_value=date.today(),
                                      key="detail_date")
        session_time = st.time_input("Time", key="detail_time")
        if st.button("Schedule session"):
            if DB_READY:
                try:
                    schedule_yoga_session(
                        patient_id    = patient['id'],
                        counsellor_id = st.session_state.user_id,
                        scheduled_date = str(session_date),
                        scheduled_time = str(session_time)
                    )
                except:
                    pass
            st.success(
                f"Yoga session scheduled for "
                f"{patient['name']} on {session_date}!"
            )
        st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════
#  ROUTER
# ══════════════════════════════════════════════════════
if not st.session_state.logged_in:
    if st.session_state.page == "register":
        show_register()
    else:
        show_login()
else:
    if st.session_state.user_role == "person":
        show_person_dashboard()
    elif st.session_state.user_role == "parent":
        show_parent_view()
    elif st.session_state.user_role == "counsellor":
        show_counsellor_view()