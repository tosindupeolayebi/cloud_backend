# import cv2
# from deepface import DeepFace


# def detect_faces(frame):
#     """Detect faces and return cropped face + bounding box areas."""
#     rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     try:
#         # 👇 disable strict detection
#         faces = DeepFace.extract_faces(
#             rgb_frame, detector_backend="opencv", enforce_detection=False
#         )
#         return [(face["face"], face["facial_area"]) for face in faces]
#     except Exception as e:
#         print(f"Error detecting faces: {str(e)}")
#         return []


# def get_embedding(face):
#     """Generate an embedding (vector) for a detected face."""
#     try:
#         embedding = DeepFace.represent(
#             face, model_name="ArcFace", enforce_detection=False
#         )[0]["embedding"]
#         return embedding
#     except Exception as e:
#         print(f"Error generating embedding: {str(e)}")
#         return None


# def draw_face_boxes(frame, face_locations, person_ids, new_face_flags):
#     """Draw boxes and labels around detected faces."""
#     for (face, area), person_id, is_new in zip(
#         face_locations, person_ids, new_face_flags
#     ):
#         x, y, w, h = area["x"], area["y"], area["w"], area["h"]

#         # Draw green box
#         cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

#         # Show person ID
#         label = f"ID: {person_id}"
#         if is_new:
#             label += " (New)"
#         cv2.putText(
#             frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2
#         )
#     return frame

import cv2
from deepface import DeepFace
import numpy as np


def detect_faces(frame):
    """Detect faces and return cropped face + bounding box areas."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    try:
        faces = DeepFace.extract_faces(
            rgb_frame, detector_backend="retinaface", enforce_detection=False
        )
        return [(face["face"], face["facial_area"]) for face in faces]
    except Exception as e:
        print(f"Error detecting faces: {str(e)}")
        return []


def get_embedding(face):
    """Generate an embedding (vector) for a detected face."""
    try:
        embedding = DeepFace.represent(
            face, model_name="ArcFace", enforce_detection=False
        )[0]["embedding"]
        return embedding
    except Exception as e:
        print(f"Error generating embedding: {str(e)}")
        return None


def draw_face_boxes(frame, face_locations, person_ids, new_flags):
    """
    Draw bounding boxes + labels for detected faces.
    face_locations = list of (face_img, area) where area can be a dict or a tuple.
    """
    for (face, area), person_id, is_new in zip(face_locations, person_ids, new_flags):
        # Handle dict vs tuple for bounding box
        if isinstance(area, dict):
            x, y, w, h = area["x"], area["y"], area["w"], area["h"]
        else:
            x, y, w, h = area  # assume tuple

        color = (
            (0, 255, 0) if not is_new else (0, 0, 255)
        )  # green for known, red for new
        label = f"ID {person_id}"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )

    return frame


# ---------------- NEW: Motion Detection ---------------- #

prev_frame_gray = None  # global memory for last frame


def detect_motion(frame, threshold=5000):
    """
    Detect motion by comparing current frame with previous frame.
    Returns True if motion is detected.
    """
    global prev_frame_gray

    # Convert to grayscale and blur to reduce noise
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (21, 21), 0)

    if prev_frame_gray is None:
        prev_frame_gray = gray
        return False

    # Frame difference
    frame_delta = cv2.absdiff(prev_frame_gray, gray)
    thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
    motion_area = np.sum(thresh) / 255  # count white pixels

    # Update previous frame
    prev_frame_gray = gray

    return motion_area > threshold
