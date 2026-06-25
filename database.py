
import mysql.connector
import hashlib
from datetime import datetime, date

def get_connection():
    return mysql.connector.connect(
        host     = "localhost",
        user     = "root",
        password = "1234",
        database = "cognijournal"
    )

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def register_user(name, email, password, role):
    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO users (name, email, password_hash, role)
            VALUES (%s, %s, %s, %s)
        """, (name, email, hash_password(password), role))
        conn.commit()
        print(f"User {name} registered!")
        return True
    except mysql.connector.IntegrityError:
        print("Email already exists!")
        return False
    finally:
        cursor.close()
        conn.close()



def login_user(email, password):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT * FROM users
        WHERE email = %s AND password_hash = %s
    """, (email, hash_password(password)))
    user = cursor.fetchone()
    cursor.close()
    conn.close()
    return user


def get_user_by_id(user_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT * FROM users WHERE id = %s", (user_id,))
    user = cursor.fetchone()
    cursor.close()
    conn.close()
    return user


def assign_patient_to_counsellor(patient_id, counsellor_id):
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO patient_counsellor (patient_id, counsellor_id)
        VALUES (%s, %s)
    """, (patient_id, counsellor_id))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Patient {patient_id} assigned to counsellor {counsellor_id}!")


def get_patients_for_counsellor(counsellor_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT u.id, u.name, u.email
        FROM users u
        JOIN patient_counsellor pc ON u.id = pc.patient_id
        WHERE pc.counsellor_id = %s
    """, (counsellor_id,))
    patients = cursor.fetchall()
    cursor.close()
    conn.close()
    return patients

def get_counsellor_for_patient(patient_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT u.id, u.name, u.email
        FROM users u
        JOIN patient_counsellor pc ON u.id = pc.counsellor_id
        WHERE pc.patient_id = %s
    """, (patient_id,))
    counsellor = cursor.fetchone()
    cursor.close()
    conn.close()
    return counsellor



def assign_parent_to_patient(patient_id, parent_id):
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO patient_parent (patient_id, parent_id)
        VALUES (%s, %s)
    """, (patient_id, parent_id))
    conn.commit()
    cursor.close()
    conn.close()


def get_patient_for_parent(parent_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT u.id, u.name, u.email
        FROM users u
        JOIN patient_parent pp ON u.id = pp.patient_id
        WHERE pp.parent_id = %s
    """, (parent_id,))
    patient = cursor.fetchone()
    cursor.close()
    conn.close()
    return patient


def get_parents_for_patient(patient_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT u.id, u.name, u.email
        FROM users u
        JOIN patient_parent pp ON u.id = pp.parent_id
        WHERE pp.patient_id = %s
    """, (patient_id,))
    parents = cursor.fetchall()
    cursor.close()
    conn.close()
    return parents



ACTIVITIES = [
    "Yoga",
    "Walking",
    "Called friend/family",
    "Gardening",
    "Reading",
    "Listened to music",
    "Cooked a meal",
    "Slept on time",
    "Went outside",
    "Exercise/Zumba",
    "Read a Book"
]

def save_activity(user_id, date, activity, is_done, photo_path=None):
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO activities
        (user_id, date, activity, is_done, photo_path)
        VALUES (%s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            is_done    = %s,
            photo_path = %s
    """, (user_id, date, activity, is_done, photo_path,
          is_done, photo_path))
    conn.commit()
    cursor.close()
    conn.close()



def get_activities_for_date(user_id, date):
    """
        Returns all 10 activities for a specific date.
    """
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT activity, is_done, photo_path
        FROM activities
        WHERE user_id = %s AND date = %s
        ORDER BY id
    """, (user_id, date))
    activities = cursor.fetchall()
    cursor.close()
    conn.close()
    return activities
    

def get_weekly_activities(user_id):
    """
     Returns activity completion for last 7 days.
     Used in person dashboard weekly view.
    """
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
            SELECT date, activity, is_done, photo_path
            FROM activities
            WHERE user_id = %s
            AND date >= DATE_SUB(CURDATE(), INTERVAL 7 DAY)
            ORDER BY date DESC, activity
    """, (user_id,))
    activities = cursor.fetchall()
    cursor.close()
    conn.close()
    return activities
    
def get_activity_score(user_id, date):
    """
    Returns completion score for the day.
    Used in LSTM feature calculation.
    completed / total → 0.0 to 1.0
    """
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT 
            COUNT(*) as total,
            SUM(is_done) as completed
        FROM activities
        WHERE user_id = %s AND date = %s
    """, (user_id, date))
    result = cursor.fetchone()
    cursor.close()
    conn.close()



    if result and result[0] > 0:
        return round(result[1] / result[0], 2)
    return 0.0
def get_patient_activity_summary(patient_id):
    """
    Returns weekly activity summary for counsellor report.
    """
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT 
            date,
            COUNT(*) as total,
            SUM(is_done) as completed,
            ROUND(SUM(is_done)/COUNT(*)*100) as completion_pct
        FROM activities
        WHERE user_id = %s
        AND date >= DATE_SUB(CURDATE(), INTERVAL 7 DAY)
        GROUP BY date
        ORDER BY date DESC
    """, (patient_id,))
    summary = cursor.fetchall()
    cursor.close()
    conn.close()
    return summary

def schedule_yoga_session(patient_id, counsellor_id,
                    scheduled_date, scheduled_time,
                    duration_mins=30):
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO yoga_sessions
        (patient_id, counsellor_id, scheduled_date,
        scheduled_time, duration_mins)
        VALUES (%s, %s, %s, %s, %s)
    """, (patient_id, counsellor_id, scheduled_date,
        scheduled_time, duration_mins))
    conn.commit()
    session_id = cursor.lastrowid
    cursor.close()
    conn.close()
    print(f"Yoga session scheduled! ID: {session_id}")
    return session_id

def get_upcoming_sessions_for_patient(patient_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT y.*, u.name as counsellor_name
        FROM yoga_sessions y
        JOIN users u ON y.counsellor_id = u.id
        WHERE y.patient_id = %s
        AND y.scheduled_date >= CURDATE()
        AND y.is_joined = FALSE
        ORDER BY y.scheduled_date, y.scheduled_time
    """, (patient_id,))
    sessions = cursor.fetchall()
    cursor.close()
    conn.close()
    return sessions

def get_all_sessions_for_counsellor(counsellor_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT y.*, u.name as patient_name
        FROM yoga_sessions y
        JOIN users u ON y.patient_id = u.id
        WHERE y.counsellor_id = %s
        ORDER BY y.scheduled_date DESC, y.scheduled_time DESC
    """, (counsellor_id,))
    sessions = cursor.fetchall()
    cursor.close()
    conn.close()
    return sessions

def join_yoga_session(session_id):
    conn   = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE yoga_sessions
        SET is_joined = TRUE,
            joined_at = NOW()
        WHERE id = %s
    """, (session_id,))
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Session {session_id} marked as joined!")

def get_session_attendance(counsellor_id):
    conn   = get_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT 
            u.name as patient_name,
            COUNT(*) as total_sessions,
            SUM(y.is_joined) as attended,
            ROUND(SUM(y.is_joined)/COUNT(*)*100) as attendance_pct
        FROM yoga_sessions y
        JOIN users u ON y.patient_id = u.id
        WHERE y.counsellor_id = %s
        GROUP BY y.patient_id
        ORDER BY attendance_pct DESC
    """, (counsellor_id,))
    attendance = cursor.fetchall()
    cursor.close()
    conn.close()
    return attendance
