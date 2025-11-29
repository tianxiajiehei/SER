from audio_prediction import detect_audio_emotion

if __name__ == "__main__":
    emotion, score = detect_audio_emotion(duration=5)  # 录5秒
    if emotion:
        print(f"检测到的情感: {emotion}, 置信度: {score:.4f}")
    else:
        print("未检测到情感")
