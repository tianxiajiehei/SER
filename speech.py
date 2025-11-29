import os
import torch
import torchaudio
from audio_prediction import (
    record_audio, 
    predict_emotion, 
    AutoFeatureExtractor, 
    AutoModelForAudioClassification, 
    emotion_labels
)

def predict_audio_emotion(model_path="SER/results/checkpoint-420", record_seconds=5):
    """
    录音 -> 预测情感
    :param model_path: 本地模型路径（包含 config.json）
    :param record_seconds: 录音时长（秒）
    :return: (emotion, score_list)
    """
    # 加载模型
    if os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "config.json")):
        print(f"加载本地模型: {model_path}")
        model = AutoModelForAudioClassification.from_pretrained(model_path)
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
    else:
        print(f"未找到本地模型: {model_path}，将加载HuggingFace Hub上的原始模型")
        model_name = "facebook/wav2vec2-base-960h"
        model = AutoModelForAudioClassification.from_pretrained(model_name)
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model.eval()

    # 临时音频文件
    temp_audio = "temp_recording.wav"
    try:
        input(f"按回车键开始录音（{record_seconds}秒）...")
        if not record_audio(temp_audio, duration=record_seconds):
            print("❌ 录音失败")
            return None, None

        # 加载音频并统一采样率
        waveform, sample_rate = torchaudio.load(temp_audio)
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)

        # 特征提取
        inputs = feature_extractor(
            waveform.squeeze().numpy(),
            sampling_rate=16000,
            return_tensors="pt",
            padding=True
        )

        # 推理
        with torch.no_grad():
            logits = model(inputs.input_values).logits

        predicted_class = torch.argmax(logits, dim=1).item()
        emotion = emotion_labels.get(predicted_class, str(predicted_class))
        score_list = logits.squeeze().tolist()

        return emotion, score_list

    finally:
        if os.path.exists(temp_audio):
            os.remove(temp_audio)
