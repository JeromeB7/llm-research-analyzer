import sqlite3
import os

try:
    conn = sqlite3.connect(os.path.join(os.path.dirname(__file__), "papers.db"))
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS papers (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        title TEXT,
        authors TEXT,
        full_text TEXT,
        summary TEXT,
        contributions TEXT,
        methodology TEXT,
        limitations TEXT,
        future_work TEXT
    )
    """)
    # Optional: Add index for search performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_title ON papers (title)")
    conn.commit()
    print("Database setup complete!")
except sqlite3.Error as e:
    print(f"Database error: {e}")
finally:
    conn.close()

