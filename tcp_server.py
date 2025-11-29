import json
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, Optional, Tuple
from datetime import datetime, timezone

# Add PoseDet/ultralytics-main to sys.path so we can import its modules
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
POSE_DIR = os.path.join(CURRENT_DIR, "PoseDet", "ultralytics-main")
if POSE_DIR not in sys.path:
    sys.path.append(POSE_DIR)

# Import detection functions
try:
    from audio_prediction import detect_audio_emotion
except Exception as import_error:
    detect_audio_emotion = None  # type: ignore
    print(f"[WARN] Failed to import detect_audio_emotion: {import_error}")

try:
    from action import detect_pose_action  # type: ignore
except Exception as import_error:
    detect_pose_action = None  # type: ignore
    print(f"[WARN] Failed to import detect_pose_action: {import_error}")


def run_audio_detection(duration_seconds: int = 5) -> Dict[str, Any]:
    result: Dict[str, Any] = {"emotion": None, "score": None, "error": None}
    if detect_audio_emotion is None:
        result["error"] = "audio module not available"
        return result
    try:
        emotion, score = detect_audio_emotion(duration=duration_seconds)
        result["emotion"] = emotion
        result["score"] = float(score) if score is not None else None
    except Exception as e:
        result["error"] = f"audio detection failed: {e}"
    return result


def run_pose_detection(display: bool = False) -> Dict[str, Any]:
    result: Dict[str, Any] = {"actions": None, "error": None}
    if detect_pose_action is None:
        result["error"] = "pose module not available"
        return result
    try:
        actions = detect_pose_action(display=display)
        result["actions"] = actions
    except Exception as e:
        result["error"] = f"pose detection failed: {e}"
    return result


def handle_client(connection: socket.socket, client_address: Tuple[str, int]) -> None:
    with connection:
        try:
            while True:
                data = connection.recv(4096)
                if not data:
                    break
                message = data.decode("utf-8", errors="ignore").strip().lower()

                if message == "ping":
                    connection.sendall(b"pong\n")
                    continue

                if message == "quit" or message == "exit":
                    connection.sendall(b"bye\n")
                    break

                if message == "start":
                    # Run audio and pose detections in parallel
                    response: Dict[str, Any] = {"status": "ok", "audio": None, "pose": None, "world_time": datetime.now(timezone.utc).isoformat()}
                    with ThreadPoolExecutor(max_workers=2) as executor:
                        futures = {
                            executor.submit(run_audio_detection, 5): "audio",
                            executor.submit(run_pose_detection, False): "pose",
                        }
                        for future in as_completed(futures):
                            key = futures[future]
                            try:
                                response[key] = future.result()
                            except Exception as e:
                                response[key] = {"error": str(e)}
                    payload = (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
                    connection.sendall(payload)
                else:
                    err = {"status": "error", "message": "unknown command", "received": message}
                    connection.sendall((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
        except Exception as e:
            try:
                err = {"status": "error", "message": f"server exception: {e}"}
                connection.sendall((json.dumps(err, ensure_ascii=False) + "\n").encode("utf-8"))
            except Exception:
                pass


def start_server(host: str = "0.0.0.0", port: int = 8999) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
        server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server_socket.bind((host, port))
        server_socket.listen(5)
        print(f"[TCP] Server listening on {host}:{port}")
        while True:
            client_conn, client_addr = server_socket.accept()
            print(f"[TCP] Client connected: {client_addr}")
            thread = threading.Thread(target=handle_client, args=(client_conn, client_addr), daemon=True)
            thread.start()


if __name__ == "__main__":
    # You can change the port if needed
    start_server(host="0.0.0.0", port=8999)