from ultralytics import YOLO
import numpy as np
import cv2

def calculate_angle(a, b, c):
    """三点法（b作顶点）"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

def calculate_distance(p1, p2):
    """计算两点间的欧式距离"""
    return np.linalg.norm(np.array(p1) - np.array(p2))

def detect_pose_action(model_path="yolo11s-pose.pt", cam_index=0, display=False):
    """
    打开摄像头拍照 → 姿态检测 → 返回动作结果
    """
    # 加载模型
    model = YOLO(model_path)

    # 打开摄像头
    cap = cv2.VideoCapture(cam_index)
    ret, frame = cap.read()
    if not ret:
        print("❌ 无法读取摄像头")
        cap.release()
        return None
    if display:
        cv2.imshow("Camera", frame)
        cv2.waitKey(1000)
    captured_frame = frame.copy()
    cap.release()
    cv2.destroyAllWindows()

    # 检测姿态
    results = model(captured_frame)
    actions_detected = []

    for result in results:
        xy = result.keypoints.xy
        if xy is not None and len(xy) > 0:
            for kps in xy:
                # 关节角度
                LEA = calculate_angle(kps[5], kps[7], kps[9])     # Left Elbow
                REA = calculate_angle(kps[6], kps[8], kps[10])    # Right Elbow
                LKA = calculate_angle(kps[11], kps[13], kps[15])  # Left Knee
                RKA = calculate_angle(kps[12], kps[14], kps[16])  # Right Knee
                LARA = calculate_angle(kps[11], kps[5], kps[9])   # Left Arm Raise
                RARA = calculate_angle(kps[12], kps[6], kps[10])  # Right Arm Raise
                LWD = calculate_distance(kps[9], kps[0])  # Left Wrist to Nose
                RWD = calculate_distance(kps[10], kps[0])  # Right Wrist to Nose
                # 判断动作
                action = "Neutral"
                if ((5 < LEA < 35) or (5 < REA < 35)) and (LARA < 40 and RARA < 40) and (LWD + RWD < 125):
                    action = "Fear"
                elif ((0 < LEA < 30) or (0 < REA < 30)) and (LARA > 60 and RARA > 60) and (LWD + RWD > 125):
                    action = "Happy"
                elif (35 < LEA < 55) or (35 < REA < 55):
                    action = "Sad"
                elif (70 < LEA < 95) or (70 < REA < 95):
                    action = "Angry"
                elif ((168 < LEA) or (168 < REA)) and ((LARA > 105) and (RARA > 105)):
                    action = "Surprise"
                elif ((175 < LEA) or (175 < REA)) and ((45 < LARA < 55) or (45 < RARA < 55)):
                    action = "Disgust"

                actions_detected.append(action)
        else:
            print("⚠️ No keypoints detected.")
            return None

    return actions_detected


# 调用示例
if __name__ == "__main__":
    result = detect_pose_action(display=True)
    if result:
        print("检测到的动作:", result)
