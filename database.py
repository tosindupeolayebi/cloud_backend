# import sqlite3
# import json
# import numpy as np
# from threading import Lock


# class Database:
#     def __init__(self, db_path="faces.db"):
#         self.conn = sqlite3.connect(db_path, check_same_thread=False)
#         self.cur = self.conn.cursor()
#         self.lock = Lock()
#         self.setup_tables()

#     def setup_tables(self):
#         with self.lock:
#             self.cur.execute(
#                 """
#                 CREATE TABLE IF NOT EXISTS persons (
#                     id INTEGER PRIMARY KEY AUTOINCREMENT,
#                     embedding TEXT,
#                     first_seen REAL,
#                     last_seen REAL
#                 )
#             """
#             )
#             self.cur.execute(
#                 """
#                 CREATE TABLE IF NOT EXISTS logs (
#                     id INTEGER PRIMARY KEY AUTOINCREMENT,
#                     person_id INTEGER,
#                     camera_id TEXT,
#                     timestamp REAL,
#                     confidence REAL,
#                     FOREIGN KEY (person_id) REFERENCES persons(id)
#                 )
#             """
#             )
#             self.cur.execute(
#                 """
#                 CREATE TABLE IF NOT EXISTS session_logs (
#                     id INTEGER PRIMARY KEY AUTOINCREMENT,
#                     session_id TEXT,
#                     log_file TEXT,
#                     start_time REAL
#                 )
#             """
#             )
#             self.conn.commit()

#     def insert_person(self, embedding, timestamp):
#         embedding_json = json.dumps(embedding.tolist())
#         with self.lock:
#             self.cur.execute(
#                 "INSERT INTO persons (embedding, first_seen, last_seen) VALUES (?, ?, ?)",
#                 (embedding_json, timestamp, timestamp),
#             )
#             self.conn.commit()
#             return self.cur.lastrowid

#     def find_similar_person(self, embedding, threshold=0.6):
#         embedding_array = np.array(embedding)
#         self.cur.execute("SELECT id, embedding FROM persons")
#         results = self.cur.fetchall()
#         max_similarity = 0
#         person_id = None
#         for pid, emb_json in results:
#             emb = np.array(json.loads(emb_json))
#             similarity = np.dot(emb, embedding_array) / (
#                 np.linalg.norm(emb) * np.linalg.norm(embedding_array)
#             )
#             if similarity > max_similarity:
#                 max_similarity = similarity
#                 person_id = pid
#         return person_id, (
#             max_similarity if person_id and max_similarity > threshold else (None, 0)
#         )

#     def update_person(self, person_id, timestamp):
#         with self.lock:
#             self.cur.execute(
#                 "UPDATE persons SET last_seen = ? WHERE id = ?", (timestamp, person_id)
#             )
#             self.conn.commit()

#     def insert_log(self, person_id, camera_id, timestamp, confidence):
#         with self.lock:
#             self.cur.execute(
#                 "INSERT INTO logs (person_id, camera_id, timestamp, confidence) VALUES (?, ?, ?, ?)",
#                 (person_id, camera_id, timestamp, confidence),
#             )
#             self.conn.commit()

#     def insert_session_log(self, session_id, log_file, start_time):
#         with self.lock:
#             self.cur.execute(
#                 "INSERT INTO session_logs (session_id, log_file, start_time) VALUES (?, ?, ?)",
#                 (session_id, log_file, start_time),
#             )
#             self.conn.commit()

#     def get_results(self):
#         with self.lock:
#             self.cur.execute("SELECT id, first_seen, last_seen FROM persons")
#             persons = [
#                 {"id": row[0], "first_seen": row[1], "last_seen": row[2]}
#                 for row in self.cur.fetchall()
#             ]
#             self.cur.execute(
#                 "SELECT id, person_id, camera_id, timestamp, confidence FROM logs"
#             )
#             logs = [
#                 {
#                     "id": row[0],
#                     "person_id": row[1],
#                     "camera_id": row[2],
#                     "timestamp": row[3],
#                     "confidence": row[4],
#                 }
#                 for row in self.cur.fetchall()
#             ]
#             return {"persons": persons, "logs": logs}

#     def close(self):
#         self.conn.close()

import sqlite3
import threading
import json
import numpy as np


class Database:
    def __init__(self, db_path="faces.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.cur = self.conn.cursor()
        self.lock = threading.Lock()
        self._create_tables()

    def _create_tables(self):
        with self.lock:
            self.cur.execute(
                """
                CREATE TABLE IF NOT EXISTS persons (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    embedding TEXT NOT NULL,
                    first_seen REAL,
                    last_seen REAL
                )
            """
            )
            self.cur.execute(
                """
                CREATE TABLE IF NOT EXISTS logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id INTEGER,
                    camera_id TEXT,
                    timestamp REAL,
                    confidence REAL,
                    FOREIGN KEY (person_id) REFERENCES persons(id)
                )
            """
            )
            self.cur.execute(
                """
                CREATE TABLE IF NOT EXISTS recordings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT,
                    filename TEXT,
                    start_time REAL,
                    end_time REAL
                )
            """
            )
            self.conn.commit()

    # ---------------- Person Handling ----------------
    def insert_person(self, embedding, timestamp):
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()
        embedding_json = json.dumps(embedding)

        with self.lock:
            self.cur.execute(
                "INSERT INTO persons (embedding, first_seen, last_seen) VALUES (?, ?, ?)",
                (embedding_json, timestamp, timestamp),
            )
            self.conn.commit()
            person_id = self.cur.lastrowid
            print(f"📥 Added new person with ID {person_id}")
            return person_id

    def update_person(self, person_id, timestamp):
        with self.lock:
            self.cur.execute(
                "UPDATE persons SET last_seen=? WHERE id=?",
                (timestamp, person_id),
            )
            self.conn.commit()

    def find_similar_person(self, embedding, threshold=0.6):
        if hasattr(embedding, "tolist"):
            embedding = embedding.tolist()

        with self.lock:
            self.cur.execute("SELECT id, embedding FROM persons")
            rows = self.cur.fetchall()

        if not rows:
            return None, None

        best_id, best_distance = None, 999
        for pid, emb_json in rows:
            db_embedding = np.array(json.loads(emb_json))
            distance = np.linalg.norm(np.array(embedding) - db_embedding)

            if distance < best_distance:
                best_distance = distance
                best_id = pid

        if best_distance < threshold:
            return best_id, best_distance
        return None, None

    # ---------------- Logs ----------------
    def insert_log(self, person_id, camera_id, timestamp, confidence):
        with self.lock:
            self.cur.execute(
                "INSERT INTO logs (person_id, camera_id, timestamp, confidence) VALUES (?, ?, ?, ?)",
                (person_id, camera_id, timestamp, confidence),
            )
            self.conn.commit()

    # ---------------- Recordings ----------------
    def insert_recording(self, camera_id, filename, start_time):
        with self.lock:
            self.cur.execute(
                "INSERT INTO recordings (camera_id, filename, start_time) VALUES (?, ?, ?)",
                (camera_id, filename, start_time),
            )
            self.conn.commit()
            return self.cur.lastrowid

    def update_recording_end(self, recording_id, end_time):
        with self.lock:
            self.cur.execute(
                "UPDATE recordings SET end_time=? WHERE id=?",
                (end_time, recording_id),
            )
            self.conn.commit()

    # ---------------- Query Helpers ----------------
    def get_results(self):
        with self.lock:
            self.cur.execute("SELECT * FROM persons")
            persons = self.cur.fetchall()
            self.cur.execute("SELECT * FROM logs")
            logs = self.cur.fetchall()
            self.cur.execute("SELECT * FROM recordings")
            recordings = self.cur.fetchall()
        return {"persons": persons, "logs": logs, "recordings": recordings}

    def list_recordings(self):
        with self.lock:
            self.cur.execute("SELECT * FROM recordings")
            return self.cur.fetchall()

    def close(self):
        self.conn.close()
