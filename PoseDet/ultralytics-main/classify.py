from ultralytics import YOLO
import numpy as np

def calculate_angle(a, b, c):
    """三点法（b作顶点）"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    return np.degrees(angle)

model = YOLO("yolo11s-pose.pt")
results = model("./PoseDet/ultralytics-main/fear.png")
for result in results:
    xy = result.keypoints.xy
    if xy is not None and len(xy) > 0:
        for pid, kps in enumerate(xy):
            print(f"\nPerson {pid+1}:")
            
            # 肘角度
            LEA = calculate_angle(kps[5], kps[7], kps[9])     # Left
            REA = calculate_angle(kps[6], kps[8], kps[10])    # Right
            # 膝角度
            LKA = calculate_angle(kps[11], kps[13], kps[15])  # Left
            RKA = calculate_angle(kps[12], kps[14], kps[16])  # Right
            # 抬手角度
            LARA = calculate_angle(kps[11], kps[5], kps[9])   # Left
            RARA = calculate_angle(kps[12], kps[6], kps[10])  # Right
            print(f"Left Elbow Angle: {LEA:.2f}°")
            print(f"Right Elbow Angle: {REA:.2f}°")
            print(f"Left Knee Angle: {LKA:.2f}°")
            print(f"Right Knee Angle: {RKA:.2f}°")
            print(f"Left Arm Raise Angle: {LARA:.2f}°")
            print(f"Right Arm Raise Angle: {RARA:.2f}°")

            action = "Neutral"
            # Fear
            if ((5 < LEA < 25) or (5 < REA < 25)) and (LARA < 50 and RARA < 50):
                action = "Fear"
            # Happy
            elif ((15 < LEA < 25) or (15 < REA < 25)) and (LARA > 50 and RARA > 50):
                action = "Happy"
            # Sad
            elif (35 < LEA < 55) or (35 < REA < 55):
                action = "Sad"
            # Angry
            elif (70 < LEA < 95) or (70 < REA < 95):
                action = "Angry"
            # Surprise
            elif (LARA > 105) and (RARA > 105):
                action = "Surprise"
            # Disgust
            elif (35 < LARA < 55) or (35 < RARA < 55):
                action = "Disgust"

            print(f"Action Category: {action}")

    else:
        print("No keypoints detected.")
