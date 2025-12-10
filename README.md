# 🎙️ Tale-Time: AI-Powered Multi-Speaker Audiobook Generator

<div align="center">
  <h3>Transform Stories into Professional Audiobooks with AI Voice Cloning and Background Music</h3>
  
  [![GitHub](https://img.shields.io/badge/GitHub-Repository-blue?logo=github)](https://github.com/Sugakabiyrarosha1/Tale-Time)
  [![Python](https://img.shields.io/badge/Python-3.10+-green?logo=python)](https://www.python.org/)
  [![License](https://img.shields.io/badge/License-See%20LICENSE-orange)](LICENSE)
</div>

---

## 📖 Overview

**Tale-Time** is an advanced audiobook generation system that combines state-of-the-art text-to-speech technology with intelligent dialogue tagging and background music generation. Built on top of IndexTTS2 and AudioX, this application enables users to create professional-quality multi-speaker audiobooks from text scripts with automatic character voice assignment, emotion detection, and cinematic background music.

### ✨ Key Features

- **🎭 Multi-Speaker Voice Cloning**: Assign unique voices to different characters using zero-shot voice cloning
- **🤖 AI-Powered Dialogue Tagging**: Automatically tag scripts with character names using Groq LLM
- **🎵 Background Music Generation**: Generate context-aware background music using AudioX
- **😊 Emotion-Aware Synthesis**: Automatically detect and synthesize emotions in dialogue
- **📚 Content Safety Screening**: Built-in content analysis for age-appropriate content
- **🎨 Voice Library Management**: Organize and reuse voice prompts across projects
- **📊 Wiki-Style Summaries**: Generate story summaries with character information
- **🎬 Professional Audio Mixing**: Automatic ducking, crossfading, and audio leveling

---

## 🏗️ Architecture

This project integrates two powerful AI systems:

1. **IndexTTS2** - For high-quality, emotionally expressive text-to-speech synthesis
2. **AudioX** - For generating context-appropriate background music

The application provides a Gradio-based web interface for easy interaction and includes advanced features like:
- Script parsing and dialogue tagging
- Speaker voice assignment
- Emotion prediction and mapping
- Background music orchestration
- Audio post-processing and mixing

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- CUDA-capable GPU (recommended for faster inference)
- FFmpeg (for audio processing)
- Git and Git LFS

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Sugakabiyrarosha1/Tale-Time.git
   cd Tale-Time
   git lfs pull  # Download large files
   ```

2. **Install dependencies using `uv` (recommended):**
   ```bash
   # Install uv if not already installed
   pip install -U uv
   
   # Install project dependencies
   uv sync --all-extras
   ```

   Or using pip:
   ```bash
   pip install -r requirements.txt
   ```

3. **Download IndexTTS2 models:**
   ```bash
   uv tool install "huggingface_hub[cli]"
   hf download IndexTeam/IndexTTS-2 --local-dir=checkpoints
   ```

   For users in China, use the mirror:
   ```bash
   export HF_ENDPOINT="https://hf-mirror.com"
   hf download IndexTeam/IndexTTS-2 --local-dir=checkpoints
   ```

4. **Set up Groq API (for dialogue tagging):**
   - Get your API key from [Groq Console](https://console.groq.com/)
   - Update `audiobook/deepseek_dialogue_tagger_groq.py` with your API key
   - Or set environment variable: `export GROQ_API_KEY="your-key-here"`

5. **Install FFmpeg:**
   - **Windows**: `scoop install ffmpeg` or download from [ffmpeg.org](https://ffmpeg.org/)
   - **Linux**: `sudo apt-get install ffmpeg`
   - **macOS**: `brew install ffmpeg`

### Running the Application

Launch the Gradio web interface:

```bash
uv run audiobook/audiobook_app.py
```

Or with Python directly:

```bash
python audiobook/audiobook_app.py
```

The interface will be available at `http://127.0.0.1:7871`

---

## 📝 Usage Guide

### Basic Workflow

1. **Summary & Safety (Wiki Tab)**
   - Paste your story text
   - Click "Build Wiki Summary" to generate a summary with character information
   - Review age ratings, themes, and content flags

2. **Auto-tag Script (Tag Tab)**
   - Paste your script or story text
   - Configure Groq model and tagging parameters
   - Click "Auto-tag with Groq" to automatically tag dialogue with character names
   - Edit the tagged script if needed

3. **Assign Voices & Render (Voices Tab)**
   - Review detected speakers
   - Assign voice prompts to each character (upload WAV files or use voice library)
   - Configure synthesis parameters:
     - Confidence threshold
     - Segment tokens
     - Emotion settings
     - Background music options
   - Click "Render Audiobook" to generate

### Script Format

The application supports scripts in the following format:

```
[Narrator] Once upon a time, there was a little girl named Red Riding Hood.

[Little Red Riding Hood] Hello, Grandma! I'm bringing you some treats.

[Wolf] What a delicious meal you'll make, little girl!

[Narrator] The wolf thought to himself.
```

Lines without tags are automatically assigned to "Narrator".

### Voice Library

- Upload voice prompts (WAV files) for reuse across projects
- Organize voices by character or project
- Preview voices before assignment

### Background Music

- Enable/disable BGM generation
- Configure scene window size for music transitions
- Adjust audio ducking parameters for voice clarity
- Set crossfade duration between scenes

---

## 📁 Project Structure

```
Tale-Time/
├── audiobook/              # Main application code
│   ├── audiobook_app.py    # Gradio web interface
│   ├── audiobook_backend.py # Core TTS orchestration
│   ├── bgm_orchestrator.py  # Background music generation
│   ├── content_screener_groq.py # Content safety analysis
│   ├── deepseek_dialogue_tagger_groq.py # Dialogue tagging
│   ├── emotion_predictor.py # Emotion detection
│   └── voice_library.py     # Voice management
├── indextts/               # IndexTTS2 core library
├── external/
│   └── AudioX/             # AudioX integration
├── checkpoints/            # Model weights (download separately)
├── outputs/                # Generated audiobooks
├── prompts/                # Voice prompt files
├── voice_library/          # Voice library storage
├── examples/               # Example voice samples
└── tools/                  # Utility scripts
```

---

## ⚙️ Configuration

### IndexTTS2 Settings

- **Confidence Threshold**: Controls emotion detection sensitivity (0.0-1.0)
- **Segment Tokens**: Maximum tokens per audio segment (affects memory usage)
- **Use Random**: Enable stochastic sampling for more natural variation
- **Emotion Alpha**: Strength of emotion influence (0.0-1.0)

### Background Music Settings

- **Scene Window Lines**: Number of lines to consider for scene-based music
- **Crossfade Seconds**: Duration of music transitions
- **Baseline DB**: Base volume level for music
- **Duck Threshold**: Voice level that triggers music ducking
- **Duck Ratio**: Amount of music reduction during speech
- **Attack/Release MS**: Ducking envelope timing

---

## 🔧 Advanced Usage

### Programmatic API

You can also use the backend directly in Python:

```python
from audiobook_backend import TTSOrchestrator, parse_script

# Initialize orchestrator
orch = TTSOrchestrator(
    cfg_path="checkpoints/config.yaml",
    model_dir="checkpoints"
)

# Set speaker voices
orch.set_speaker("Narrator", "prompts/narrator.wav")
orch.set_speaker("Character1", "prompts/character1.wav")

# Parse and process script
script_text = """
[Narrator] This is a test.
[Character1] Hello, world!
"""

manifest = orch.run(
    script_text=script_text,
    speaker_prompts={"Narrator": "prompts/narrator.wav"},
    chapter_name="Chapter 1",
    use_random=False,
    bgm_enabled=True
)

print(f"Output: {manifest['outputs']['final_mix_mp3']}")
```

---

## 🐛 Troubleshooting

### Common Issues

1. **FFmpeg not found**
   - Ensure FFmpeg is installed and in your PATH
   - Restart your terminal after installation

2. **Out of memory errors**
   - Reduce `seg_tokens` parameter
   - Disable background music generation
   - Use FP16 inference (if supported)

3. **Slow generation**
   - Use GPU acceleration (CUDA)
   - Reduce segment size
   - Disable background music for faster generation

4. **Groq API errors**
   - Verify your API key is correct
   - Check API rate limits
   - Try a different Groq model

---

## 📄 License

This project is built on top of:
- **IndexTTS2**: Licensed under [Bilibili Model Use License Agreement](LICENSE)
- **AudioX**: Licensed under [CC-BY-NC](external/AudioX/LICENSE)

Please refer to the respective license files for detailed terms and conditions.

---

## 🙏 Acknowledgments

This project would not be possible without the excellent work of the following projects and teams:

### Core Technologies

1. **[IndexTTS2](https://github.com/index-tts/index-tts)** by Bilibili IndexTTS Team
   - **Paper**: [IndexTTS2: A Breakthrough in Emotionally Expressive and Duration-Controlled Auto-Regressive Zero-Shot Text-to-Speech](https://arxiv.org/abs/2506.21619)
   - **Repository**: https://github.com/index-tts/index-tts
   - **HuggingFace**: https://huggingface.co/IndexTeam/IndexTTS-2
   - Provides the core text-to-speech synthesis engine with emotion control and voice cloning capabilities

2. **[AudioX](https://github.com/ZeyueT/AudioX)** by HKUST Audio Team
   - **Paper**: [AudioX: Diffusion Transformer for Anything-to-Audio Generation](https://arxiv.org/abs/2503.10522)
   - **Repository**: https://github.com/ZeyueT/AudioX
   - **HuggingFace**: https://huggingface.co/HKUSTAudio/AudioX
   - Provides background music generation capabilities for enhanced audiobook experience

### IndexTTS2 Acknowledgments

IndexTTS2 acknowledges the following projects:
- [tortoise-tts](https://github.com/neonbjb/tortoise-tts)
- [XTTSv2](https://github.com/coqui-ai/TTS)
- [BigVGAN](https://github.com/NVIDIA/BigVGAN)
- [wenet](https://github.com/wenet-e2e/wenet)
- [icefall](https://github.com/k2-fsa/icefall)
- [maskgct](https://github.com/open-mmlab/Amphion/tree/main/models/tts/maskgct)
- [seed-vc](https://github.com/Plachtaa/seed-vc)

### Additional Credits

- **Groq** for providing fast LLM inference for dialogue tagging
- **Gradio** for the web interface framework
- **FFmpeg** for audio processing capabilities

---

## 📚 Citation

If you use this project in your research, please cite the underlying technologies:

### IndexTTS2
```bibtex
@article{zhou2025indextts2,
  title={IndexTTS2: A Breakthrough in Emotionally Expressive and Duration-Controlled Auto-Regressive Zero-Shot Text-to-Speech},
  author={Siyi Zhou, Yiquan Zhou, Yi He, Xun Zhou, Jinchao Wang, Wei Deng, Jingchen Shu},
  journal={arXiv preprint arXiv:2506.21619},
  year={2025}
}
```

### AudioX
```bibtex
@article{tian2025audiox,
  title={AudioX: Diffusion Transformer for Anything-to-Audio Generation},
  author={Tian, Zeyue and Jin, Yizhu and Liu, Zhaoyang and Yuan, Ruibin and Tan, Xu and Chen, Qifeng and Xue, Wei and Guo, Yike},
  journal={arXiv preprint arXiv:2503.10522},
  year={2025}
}
```

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

---

## 📧 Contact

For questions, issues, or suggestions:
- **Repository**: https://github.com/Sugakabiyrarosha1/Tale-Time
- **Issues**: https://github.com/Sugakabiyrarosha1/Tale-Time/issues

---

## ⚠️ Disclaimer

This project is built for research and educational purposes. Please ensure you have the right to use any voice samples you provide for voice cloning. The generated content should comply with applicable laws and regulations in your jurisdiction.

---

<div align="center">
  <p>Made with ❤️ using IndexTTS2 and AudioX</p>
  <p>⭐ Star this repo if you find it useful!</p>
</div>
