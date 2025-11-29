import os
import warnings
import torch
import torchaudio
import numpy as np
import pyaudio
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

# 设置环境变量来禁用 TensorFlow 的 oneDNN 警告
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore')

# 情感标签映射
emotion_labels = {
    0: "angry",
    1: "disgust",
    2: "fear",
    3: "happy",
    4: "neutral",
    5: "sad",
    6: "surprise"
}

def record_audio(duration=5, sample_rate=16000):
    """录制音频，返回 waveform 和 sample_rate"""
    CHUNK = 1024
    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    try:
        p = pyaudio.PyAudio()
        if p.get_device_count() == 0:
            print("未找到音频输入设备")
            return None, None
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=sample_rate,
                        input=True,
                        frames_per_buffer=CHUNK)
        print("开始录音...")
        frames = []
        for _ in range(0, int(sample_rate / CHUNK * duration)):
            data = stream.read(CHUNK)
            frames.append(data)
        print("录音结束")
        stream.stop_stream()
        stream.close()
        p.terminate()

        # 转 numpy 数组
        audio_data = b''.join(frames)
        waveform = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
        waveform = torch.from_numpy(waveform).unsqueeze(0)
        return waveform, sample_rate
    except Exception as e:
        print(f"录音时发生错误: {str(e)}")
        return None, None

def predict_emotion(waveform, sample_rate, model, feature_extractor):
    """预测音频情感"""
    try:
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
            sample_rate = 16000

        inputs = feature_extractor(
            waveform.squeeze().numpy(),
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True
        )
        with torch.no_grad():
            logits = model(inputs.input_values).logits

        scores = torch.softmax(logits, dim=1).cpu().numpy()[0]
        predicted_class = int(torch.argmax(logits, dim=1).item())
        predicted_emotion = emotion_labels[predicted_class]
        predicted_score = float(scores[predicted_class])
        return predicted_emotion, predicted_score
    except Exception as e:
        print(f"预测时发生错误: {str(e)}")
        return None, None

def detect_audio_emotion(duration=5, model_path="./results/checkpoint-420", base_model="facebook/wav2vec2-base"):
    """
    录制音频并预测情感
    :param duration: 录音时长（秒）
    :param model_path: 微调后的情感识别模型路径
    :param base_model: HuggingFace 基础模型名
    :return: (emotion, score)
    """
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(base_model)
        model = AutoModelForAudioClassification.from_pretrained(model_path)

        waveform, sample_rate = record_audio(duration=duration, sample_rate=16000)
        if waveform is None:
            return None, None

        emotion, score = predict_emotion(waveform, sample_rate, model, feature_extractor)
        return emotion, score
    except Exception as e:
        print(f"程序发生错误: {str(e)}")
        return None, None
