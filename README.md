to start code:

Start-Process .\mediamtx.exe
python server.py
python client.py camera1 rtsp://localhost:8554/camera1

For a second stream (use a video file if no second webcam):
python client.py camera2 rtsp://localhost:8554/camera2 test_video.mp4
Visit http://localhost:8000/results in a browser to see JSON
