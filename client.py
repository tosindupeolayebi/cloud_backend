# import cv2
# import subprocess
# from face_analyze import detect_faces, draw_face_boxes


# def stream(server_url, camera_index=0):
#     cap = cv2.VideoCapture(camera_index)

#     width = int(cap.get(3))
#     height = int(cap.get(4))
#     fps = int(cap.get(5)) or 15  # fallback to 15 if 0

#     ffmpeg_command = [
#         "ffmpeg",
#         "-y",
#         "-f",
#         "rawvideo",
#         "-pix_fmt",
#         "bgr24",
#         "-s",
#         f"{width}x{height}",
#         "-r",
#         str(fps),
#         "-i",
#         "-",  # stdin input
#         "-c:v",
#         "libx264",
#         "-preset",
#         "ultrafast",
#         "-f",
#         "rtsp",
#         server_url,
#     ]

#     process = subprocess.Popen(ffmpeg_command, stdin=subprocess.PIPE)

#     person_id_counter = 0

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break

#         # === FACE DETECTION ===
#         faces = detect_faces(frame)

#         person_ids = []
#         new_face_flags = []
#         for _ in faces:
#             person_id_counter += 1
#             person_ids.append(person_id_counter)
#             new_face_flags.append(True)

#         # Processed frame with boxes
#         processed_frame = draw_face_boxes(
#             frame.copy(), faces, person_ids, new_face_flags
#         )

#         # Show preview locally
#         cv2.imshow("Face Detection Preview", processed_frame)

#         # === STREAM PROCESSED VIDEO ===
#         process.stdin.write(processed_frame.tobytes())

#         if cv2.waitKey(1) & 0xFF == ord("q"):
#             break

#     cap.release()
#     process.stdin.close()
#     process.wait()
#     cv2.destroyAllWindows()


# if __name__ == "__main__":
#     # Example: rtsp://localhost:8554/camera1
#     stream("rtsp://localhost:8554/camera1")

import cv2
import subprocess


def stream(server_url, camera_index=0):
    cap = cv2.VideoCapture(camera_index)

    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = int(cap.get(5)) or 15

    ffmpeg_command = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",  # stdin input
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-f",
        "rtsp",
        server_url,
    ]

    process = subprocess.Popen(ffmpeg_command, stdin=subprocess.PIPE)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Write frames directly to ffmpeg (for RTSP)
        process.stdin.write(frame.tobytes())

        # cv2.imshow("Camera Preview", frame)
        # if cv2.waitKey(1) & 0xFF == ord("q"):
        #     break

    cap.release()
    process.stdin.close()
    process.wait()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # Example usage: python client.py rtsp://localhost:8554/camera1
    stream("rtsp://localhost:8554/camera1")
