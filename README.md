# 语音情感识别 (Speech Emotion Recognition - SER) 项目

## 项目介绍

这是一个基于深度学习的语音情感识别系统，使用Facebook AI的Wav2Vec2预训练模型和Transformer架构来识别语音中的情感。该项目支持实时录音情感检测、TCP服务部署，并集成了姿态检测功能，实现多模态情感分析。

### 主要功能

- 实时音频录制和情感识别
- 基于Wav2Vec2的高精度情感分类（准确率达99.6%）
- 支持7种情感类别：愤怒、厌恶、恐惧、快乐、中性、悲伤和惊讶
- TCP服务接口，便于集成到其他应用
- 多进程并行处理音频和姿态检测
- 简洁的命令行界面

## 目录结构

```
SER/
├── audio_prediction.py      # 音频录制和情感预测核心功能
├── speech.py                # 录音预测封装模块
├── main.py                  # 项目主入口
├── tcp_server.py            # TCP服务器实现
├── results/                 # 训练模型结果
│   └── checkpoint-420/      # 训练好的模型文件
├── TESS Toronto emotional speech set data/  # TESS情感语音数据集
├── PoseDet/                 # 姿态检测相关代码
├── datasets/                # 数据集目录
├── Pic/                     # 图片资源目录
├── runs/                    # 运行结果目录
├── yolo11n.pt               # YOLO模型权重
├── yolo11s-pose.pt          # YOLO姿态检测模型权重
├── Speech Emotion Recognition Transformers - Wav2Vec2.ipynb  # 训练笔记本
└── .venv/                   # Python虚拟环境
```

## 数据集介绍

项目使用**TESS Toronto情感语音数据集**，这是一个高质量的情感语音语料库，包含：

- 两个女性说话人：一位26岁(YAF)和一位64岁(OAF)的女演员
- 7种情感类别：愤怒(angry)、厌恶(disgust)、恐惧(fear)、快乐(happy)、中性(neutral)、悲伤(sad)、惊喜(surprise/pleasant_surprise)
- 每个说话人在每种情感下录制约200个不同单词
- 总计约2800个WAV格式音频文件
- 所有单词都以"Say the word _"的格式呈现

数据按说话人和情感分类组织在不同文件夹中，文件命名格式为`[说话人]_[单词]_[情感].wav`。

## 技术栈

- **Python 3.8+**
- **PyTorch/TorchAudio**: 音频处理和深度学习框架
- **Transformers (Hugging Face)**: 提供Wav2Vec2预训练模型
- **pyaudio**: 音频录制功能
- **NumPy**: 数值计算
- **Socket/Threading**: TCP服务器实现
- **YOLO**: 姿态检测（可选功能）

## 安装指南

### 1. 克隆项目（如果适用）

```bash
git clone <repository-url>
cd SER
```

### 2. 创建并激活虚拟环境

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/MacOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

如果requirements.txt不存在，请安装以下核心依赖：

```bash
pip install torch torchvision torchaudio transformers pyaudio numpy
```

### 4. 准备数据集

TESS数据集应放置在`TESS Toronto emotional speech set data`目录中。如果需要，您可以从以下链接下载：
- [Kaggle: TESS Toronto emotional speech set](https://www.kaggle.com/ejlok1/toronto-emotional-speech-set-tess)

### 5. 准备预训练模型

确保`results/checkpoint-420`目录中包含以下文件：
- `config.json`
- `model.safetensors`
- 其他必要的模型文件

## 使用方法

### 1. 基本使用 - 命令行预测

运行主程序进行实时录音和情感预测：

```bash
python main.py
```

程序将录制5秒钟音频并输出检测到的情感和置信度。

### 2. 自定义录音时长

修改`main.py`中的录音时长参数：

```python
emotion, score = detect_audio_emotion(duration=10)  # 录制10秒
```

### 3. 启动TCP服务器

启动TCP服务器，提供网络API接口：

```bash
python tcp_server.py
```

服务器默认监听在`0.0.0.0:8999`端口。

### 4. TCP API使用

连接到TCP服务器后，可以发送以下命令：

- `ping`: 测试连接，返回`pong`
- `start`: 开始音频情感检测和姿态检测（如果可用），返回JSON格式的检测结果
- `quit`/`exit`: 关闭连接

示例响应格式：

```json
{
  "status": "ok",
  "audio": {
    "emotion": "happy",
    "score": 0.9876,
    "error": null
  },
  "pose": {
    "actions": [...],
    "error": null
  },
  "world_time": "2023-01-01T12:00:00Z"
}
```

## API文档

### 1. audio_prediction.py

#### detect_audio_emotion(duration=5, model_path="./results/checkpoint-420", base_model="facebook/wav2vec2-base")

录制音频并预测情感。

- **参数**:
  - `duration`: 录音时长（秒）
  - `model_path`: 微调后的情感识别模型路径
  - `base_model`: HuggingFace基础模型名
- **返回值**:
  - 元组`(emotion, score)`，分别为预测的情感标签和置信度

#### record_audio(duration=5, sample_rate=16000)

录制音频。

- **参数**:
  - `duration`: 录音时长（秒）
  - `sample_rate`: 采样率
- **返回值**:
  - 元组`(waveform, sample_rate)`

#### predict_emotion(waveform, sample_rate, model, feature_extractor)

预测音频情感。

- **参数**:
  - `waveform`: 音频波形张量
  - `sample_rate`: 采样率
  - `model`: 音频分类模型
  - `feature_extractor`: 特征提取器
- **返回值**:
  - 元组`(emotion, score)`

### 2. tcp_server.py

#### start_server(host="0.0.0.0", port=8999)

启动TCP服务器。

- **参数**:
  - `host`: 主机地址
  - `port`: 端口号

#### run_audio_detection(duration_seconds=5)

运行音频情感检测。

- **参数**:
  - `duration_seconds`: 录音时长
- **返回值**:
  - 字典，包含情感检测结果

## 模型训练

项目包含Jupyter笔记本`Speech Emotion Recognition Transformers - Wav2Vec2.ipynb`用于模型训练和微调。您可以使用它：

1. 加载和预处理TESS数据集
2. 微调Wav2Vec2模型
3. 评估模型性能
4. 保存最佳模型

## 注意事项

1. 确保您的系统有可用的麦克风设备
2. 录音时尽量保持环境安静，以获得更准确的结果
3. 首次使用时，模型加载可能需要一些时间
4. 姿态检测功能是可选的，需要确保YOLO模型权重文件存在
5. TCP服务器支持多客户端连接，但为获得最佳性能，建议限制并发连接数

## 性能指标

- **准确率**: 99.6%
- **支持的情感类别**: 7种
- **实时性**: 支持近实时处理（取决于硬件性能）

## 扩展和改进

1. 添加更多情感类别支持
2. 集成更多数据源进行模型训练
3. 添加Web界面
4. 优化实时处理性能
5. 添加更多语言支持

## 许可证

本项目采用MIT许可证。

## 参考资料

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [PyTorch Audio](https://pytorch.org/audio/stable/index.html)
- [TESS Toronto emotional speech set](https://www.kaggle.com/ejlok1/toronto-emotional-speech-set-tess)
- [Wav2Vec2论文](https://arxiv.org/abs/2006.11477)
