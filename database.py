import sqlite3

def create_connection():
    return sqlite3.connect("db/heart.db")

def create_tables():
    conn = create_connection()
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS raw_data (
        age INTEGER,
        gender INTEGER,
        smoke INTEGER,
        alco INTEGER,
        active INTEGER,
        cardio INTEGER
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS processed_data (
        age INTEGER,
        gender INTEGER,
        other_factors REAL,
        bmi REAL,
        ap_hi INTEGER,
        ap_lo INTEGER,
        cholesterol INTEGER,
        gluc INTEGER,
        target REAL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS results (
        model TEXT,
        accuracy REAL,
        precision REAL,
        time REAL
    )
    """)

    conn.commit()
    conn.close()