# 🎵 AI Music Generation Using Deep Learning

## 📌 Project Overview
This project uses Artificial Intelligence and Deep Learning to generate new music automatically.

An LSTM (Long Short-Term Memory) neural network is trained using MIDI music files to learn musical patterns and generate new musical sequences.

## 🚀 Technologies Used
- Python
- TensorFlow
- Keras
- NumPy
- Music21
- MIDIUtil
- LSTM Neural Network

## 📂 Project Structure

```text
CodeAlpha_AI_Music_Generation/
│
├── dataset/
│   └── midi_files/
│       ├── music1.mid
│       ├── music2.mid
│       ├── music3.mid
│       └── music4.mid
│
├── main.py
├── requirements.txt
├── README.md
├── generated_music.mid
└── music_model.keras
```

## ✨ Features
- MIDI music dataset collection
- Music note extraction
- Data preprocessing
- LSTM deep learning model
- AI-based music generation
- MIDI file generation
- Trained model saving

## 🧠 Model Training
The LSTM model was trained using MIDI music data.

- Training Epochs: 30
- Training Sequences: 38,873
- Final Training Accuracy: 75.71%
- Final Training Loss: 0.8869

## 🎼 Generated Output
The trained model generates a new MIDI music file.

**Output file:** `generated_music.mid`

The generated music can be played using a MIDI-compatible music player.

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/siddhusingh21467-lab/CodeAlpha_AI_Music_Generation.git
```

### 2. Open the project folder

```bash
cd CodeAlpha_AI_Music_Generation
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python main.py
```

## 🎯 Internship Task
**CodeAlpha Internship – Task 3: Music Generation with AI**

## 👨‍💻 Author
Siddhant Singh

GitHub: https://github.com/siddhusingh21467-lab
