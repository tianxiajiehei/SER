# Speech Emotion Recognition (SER) Project

## Project Introduction

This is a deep learning-based speech emotion recognition system that uses Facebook AI's Wav2Vec2 pre-trained model and Transformer architecture to identify emotions in speech. The project supports real-time audio recording and emotion detection, TCP service deployment, and integrates pose detection functionality to achieve multimodal emotion analysis.

### Key Features

- Real-time audio recording and emotion recognition
- High-precision emotion classification based on Wav2Vec2 (99.6% accuracy)
- Support for 7 emotion categories: anger, disgust, fear, happiness, neutral, sadness, and surprise
- TCP service interface for easy integration with other applications
- Multi-process parallel processing of audio and pose detection
- Clean command-line interface

## Directory Structure

```
SER/
├── audio_prediction.py      # Core functionality for audio recording and emotion prediction
├── speech.py                # Recording and prediction wrapper module
├── main.py                  # Project main entry point
├── tcp_server.py            # TCP server implementation
├── results/                 # Training model results
│   └── checkpoint-420/      # Trained model files
├── TESS Toronto emotional speech set data/  # TESS emotional speech dataset
├── PoseDet/                 # Pose detection related code
├── datasets/                # Dataset directory
├── Pic/                     # Image resources directory
├── runs/                    # Run results directory
├── yolo11n.pt               # YOLO model weights
├── yolo11s-pose.pt          # YOLO pose detection model weights
├── Speech Emotion Recognition Transformers - Wav2Vec2.ipynb  # Training notebook
└── .venv/                   # Python virtual environment
```

## Dataset Introduction

The project uses the **TESS Toronto Emotional Speech Set**, a high-quality emotional speech corpus containing:

- Two female speakers: a 26-year-old (YAF) and a 64-year-old (OAF) actress
- 7 emotion categories: angry, disgust, fear, happy, neutral, sad, surprise/pleasant_surprise
- Each speaker recorded approximately 200 different words for each emotion
- Total of approximately 2800 WAV format audio files
- All words are presented in the format "Say the word _"

Data is organized in separate folders by speaker and emotion, with file naming format `[speaker]_[word]_[emotion].wav`.

## Technology Stack

- **Python 3.8+**
- **PyTorch/TorchAudio**: Audio processing and deep learning framework
- **Transformers (Hugging Face)**: Provides Wav2Vec2 pre-trained model
- **pyaudio**: Audio recording functionality
- **NumPy**: Numerical calculations
- **Socket/Threading**: TCP server implementation
- **YOLO**: Pose detection (optional feature)

## Installation Guide

### 1. Clone the Project (if applicable)

```bash
git clone <repository-url>
cd SER
```

### 2. Create and Activate Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# Linux/MacOS
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If requirements.txt doesn't exist, install the following core dependencies:

```bash
pip install torch torchvision torchaudio transformers pyaudio numpy
```

### 4. Prepare Dataset

The TESS dataset should be placed in the `TESS Toronto emotional speech set data` directory. If needed, you can download it from:
- [Kaggle: TESS Toronto emotional speech set](https://www.kaggle.com/ejlok1/toronto-emotional-speech-set-tess)

### 5. Prepare Pre-trained Model

Ensure the `results/checkpoint-420` directory contains the following files:
- `config.json`
- `model.safetensors`
- Other necessary model files

## Usage

### 1. Basic Usage - Command Line Prediction

Run the main program for real-time recording and emotion prediction:

```bash
python main.py
```

The program will record 5 seconds of audio and output the detected emotion and confidence score.

### 2. Custom Recording Duration

Modify the recording duration parameter in `main.py`:

```python
emotion, score = detect_audio_emotion(duration=10)  # Record for 10 seconds
```

### 3. Start TCP Server

Start the TCP server to provide network API interface:

```bash
python tcp_server.py
```

The server listens on `0.0.0.0:8999` port by default.

### 4. TCP API Usage

After connecting to the TCP server, you can send the following commands:

- `ping`: Test connection, returns `pong`
- `start`: Start audio emotion detection and pose detection (if available), returns JSON-formatted detection results
- `quit`/`exit`: Close connection

Example response format:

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

## API Documentation

### 1. audio_prediction.py

#### detect_audio_emotion(duration=5, model_path="./results/checkpoint-420", base_model="facebook/wav2vec2-base")

Record audio and predict emotion.

- **Parameters**:
  - `duration`: Recording duration (seconds)
  - `model_path`: Path to the fine-tuned emotion recognition model
  - `base_model`: HuggingFace base model name
- **Returns**:
  - Tuple `(emotion, score)`, representing predicted emotion label and confidence

#### record_audio(duration=5, sample_rate=16000)

Record audio.

- **Parameters**:
  - `duration`: Recording duration (seconds)
  - `sample_rate`: Sampling rate
- **Returns**:
  - Tuple `(waveform, sample_rate)`

#### predict_emotion(waveform, sample_rate, model, feature_extractor)

Predict audio emotion.

- **Parameters**:
  - `waveform`: Audio waveform tensor
  - `sample_rate`: Sampling rate
  - `model`: Audio classification model
  - `feature_extractor`: Feature extractor
- **Returns**:
  - Tuple `(emotion, score)`

### 2. tcp_server.py

#### start_server(host="0.0.0.0", port=8999)

Start the TCP server.

- **Parameters**:
  - `host`: Host address
  - `port`: Port number

#### run_audio_detection(duration_seconds=5)

Run audio emotion detection.

- **Parameters**:
  - `duration_seconds`: Recording duration
- **Returns**:
  - Dictionary containing emotion detection results

## Model Training

The project includes the Jupyter notebook `Speech Emotion Recognition Transformers - Wav2Vec2.ipynb` for model training and fine-tuning. You can use it to:

1. Load and preprocess the TESS dataset
2. Fine-tune the Wav2Vec2 model
3. Evaluate model performance
4. Save the best model

## Notes

1. Ensure your system has an available microphone device
2. Try to keep the environment quiet during recording for more accurate results
3. Model loading may take some time on first use
4. The pose detection feature is optional and requires the YOLO model weight files
5. The TCP server supports multiple client connections, but for optimal performance, it's recommended to limit concurrent connections

## Performance Metrics

- **Accuracy**: 99.6%
- **Supported Emotion Categories**: 7
- **Real-time Capability**: Supports near real-time processing (depending on hardware performance)

## Extensions and Improvements

1. Add support for more emotion categories
2. Integrate more data sources for model training
3. Add web interface
4. Optimize real-time processing performance
5. Add support for more languages

## License

This project is licensed under the MIT License.

## References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers/index)
- [PyTorch Audio](https://pytorch.org/audio/stable/index.html)
- [TESS Toronto emotional speech set](https://www.kaggle.com/ejlok1/toronto-emotional-speech-set-tess)
- [Wav2Vec2 Paper](https://arxiv.org/abs/2006.11477)
