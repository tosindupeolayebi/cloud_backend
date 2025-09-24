# from fastapi import FastAPI
# import cv2
# import threading
# import time
# import os
# from datetime import datetime
# from face_analyze import detect_faces, get_embedding, draw_face_boxes
# from database import Database

# app = FastAPI()

# db = Database()
# streams = {
#     "camera1": "rtsp://localhost:8554/camera1",
#     "camera2": "rtsp://localhost:8554/camera2",
# }


# def process_stream(camera_id: str, url: str, session_id: str):
#     log_file = f"logs/session_{session_id}_{camera_id}.txt"
#     os.makedirs("logs", exist_ok=True)
#     with open(log_file, "a") as f:
#         f.write(f"Started session {session_id} for {camera_id} at {datetime.now()}\n")

#     db.insert_session_log(session_id, log_file, time.time())

#     cap = cv2.VideoCapture(url)
#     last_process = 0
#     cv2.namedWindow(f"Camera {camera_id}", cv2.WINDOW_NORMAL)

#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
#         if time.time() - last_process >= 5:
#             frame = cv2.resize(frame, (1280, 720))
#             faces = detect_faces(frame)
#             person_ids = []
#             new_face_flags = []

#             for face, _ in faces:
#                 embedding = get_embedding(face)
#                 if embedding is not None:
#                     person_id, similarity = db.find_similar_person(embedding)
#                     is_new = person_id is None
#                     if is_new:
#                         person_id = db.insert_person(embedding, time.time())
#                         log_entry = f"New face detected, assigned ID {person_id}"
#                     else:
#                         db.update_person(person_id, time.time())
#                         log_entry = (
#                             f"Matched person {person_id} (similarity: {similarity:.2f})"
#                         )
#                     db.insert_log(person_id, camera_id, time.time(), similarity)
#                     with open(log_file, "a") as f:
#                         f.write(f"{datetime.now()}: {log_entry}\n")
#                     person_ids.append(person_id)
#                     new_face_flags.append(is_new)

#             frame = draw_face_boxes(frame, faces, person_ids, new_face_flags)
#             last_process = time.time()

#         cv2.imshow(f"Camera {camera_id}", frame)
#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     cap.release()
#     cv2.destroyWindow(f"Camera {camera_id}")


# @app.get("/")
# async def root():
#     return {"message": "Face recognition server running"}


# @app.get("/results")
# async def get_results():
#     return db.get_results()


# @app.on_event("startup")
# async def startup_event():
#     session_id = str(int(time.time()))
#     for camera_id, url in streams.items():
#         threading.Thread(
#             target=process_stream, args=(camera_id, url, session_id)
#         ).start()


# if __name__ == "__main__":
#     import uvicorn

#     uvicorn.run(app, host="0.0.0.0", port=8000)


import cv2
import time
import os
from face_analyze import detect_faces, get_embedding, draw_face_boxes, detect_motion
from database import Database


def analyze_stream(
    stream_url: str, camera_id: str, db: Database, output_dir="recordings"
):
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        print(f"❌ Failed to open stream: {stream_url}")
        return

    os.makedirs(output_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = None
    recording = False
    recording_id = None
    last_motion_time = 0
    cooldown = 10  # stop recording 10s after no motion

    print(f"📡 Starting analysis for {camera_id} on {stream_url}")

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Failed to read frame, stopping.")
            break

        timestamp = time.time()
        frame_count += 1

        # ---------------- Motion Detection ----------------
        motion_detected = detect_motion(frame)
        if motion_detected:
            print("🚶 Motion detected!")
            last_motion_time = timestamp
            if not recording:
                filename = f"{output_dir}/{camera_id}_{int(timestamp)}.mp4"
                out_writer = cv2.VideoWriter(
                    filename,
                    fourcc,
                    20.0,
                    (frame.shape[1], frame.shape[0]),
                )
                recording = True
                recording_id = db.insert_recording(camera_id, filename, timestamp)
                print(f"🎥 Started recording: {filename}")

        elif recording and (timestamp - last_motion_time > cooldown):
            recording = False
            if out_writer:
                out_writer.release()
                out_writer = None
            if recording_id:
                db.update_recording_end(recording_id, timestamp)
                print(f"🛑 Stopped recording (ID {recording_id})")

        # ---------------- Face Detection (every 5 frames, downscaled) ----------------
        person_ids, new_flags = [], []

        if frame_count % 5 == 0:
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            face_locations = detect_faces(small_frame)
            print(f"📸 Detected {len(face_locations)} face(s) in this frame")

            # Scale boxes back to original
            scaled_faces = []
            for face, area in face_locations:
                if isinstance(area, dict):
                    x, y, w, h = area["x"], area["y"], area["w"], area["h"]
                else:
                    x, y, w, h = area
                scaled_faces.append((face, (x * 2, y * 2, w * 2, h * 2)))
            face_locations = scaled_faces

            for face, area in face_locations:
                embedding = get_embedding(face)
                if embedding is None:
                    print("⚠️ Skipping face: embedding generation failed")
                    continue

                person_id, confidence = db.find_similar_person(embedding, threshold=0.6)
                if person_id:
                    db.update_person(person_id, timestamp)
                    new_face = False
                    print(
                        f"✅ Recognized Person {person_id} (distance: {confidence:.3f})"
                    )
                else:
                    person_id = db.insert_person(embedding, timestamp)
                    new_face = True
                    print(f"🆕 New person detected -> Assigned ID {person_id}")

                db.insert_log(
                    person_id, camera_id, timestamp, confidence if confidence else 0.0
                )
                person_ids.append(person_id)
                new_flags.append(new_face)

            if face_locations:
                frame = draw_face_boxes(frame, face_locations, person_ids, new_flags)

        # ---------------- Recording ----------------
        if recording and out_writer:
            out_writer.write(frame)

        # Timestamp overlay
        cv2.putText(
            frame,
            time.strftime("%H:%M:%S"),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        cv2.imshow("Camera Feed", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("👋 Quitting analysis loop")
            break

    cap.release()
    if out_writer:
        out_writer.release()
    cv2.destroyAllWindows()
    print("✅ Analysis stopped.")


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print("Usage: python server.py <camera_id> <rtsp_url>")
        sys.exit(1)

    camera_id = sys.argv[1]
    rtsp_url = sys.argv[2]

    db = Database()
    analyze_stream(rtsp_url, camera_id, db)
    db.close()
