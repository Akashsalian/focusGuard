# 👁️ FocusGuard

**A real-time AI wellness monitor that protects your eyes and posture while you work.**

FocusGuard uses a custom-trained computer vision model to detect when you're sitting too close to your screen, tracks your blink rate to prevent eye strain, reminds you to take breaks, and includes a local AI wellness assistant powered by a RAG pipeline — all running completely offline on your machine.

---

## 🎥 Demo

> *(Add your screen recording link here once you have one — YouTube unlisted or Google Drive)*

| Safe Distance | Too Close Alert |
|---|---|
| ✅ Green border, normal monitoring | 🚨 Red alert + browser notification |

---

## 🧠 What Makes This Project Different

Most "AI projects" just call an LLM API. FocusGuard does real machine learning work:

- **Trained my own classifier** — collected face image data, extracted 478 facial landmarks per image using MediaPipe, and trained a Random Forest model from scratch (95% cross-validation accuracy)
- **Real-time computer vision pipeline** — live webcam processing with OpenCV + MediaPipe at 30fps
- **Custom RAG system** — built a local retrieval-augmented generation pipeline using ChromaDB for vector search, combined with live session data for personalized responses
- **Fully offline** — the AI chatbot runs on a local LLM via Ollama, no API keys, no external calls, complete privacy

---

## 🏗️ How It Works

```
Webcam Frame (30fps)
        ↓
MediaPipe Face Mesh → 478 facial landmark points (x, y, z)
        ↓
        ├──→ Random Forest Classifier → Proximity Detection (safe / too close)
        ├──→ Eye Aspect Ratio (EAR) Math → Blink Rate & Drowsiness Detection
        └──→ Session Timer → Screen Time & Break Reminders
        ↓
FastAPI + WebSocket → pushes live data to browser every 500ms
        ↓
JavaScript Dashboard → real-time UI updates, charts, alerts
```

### RAG Wellness Chatbot

```
User Question
        ↓
ChromaDB Vector Search → retrieves relevant chunks from health knowledge base
        ↓
Combined with LIVE session data (blink rate, screen time, proximity status)
        ↓
Local LLM (Llama 3.2 / Mistral via Ollama) → generates personalized response
```

The chatbot doesn't just answer generically — it reads your actual current blink rate, screen time and distance status before responding.

---

## 🛠️ Tech Stack

**Computer Vision & ML**
- OpenCV — webcam capture and frame processing
- MediaPipe — facial landmark detection (478 points)
- scikit-learn — Random Forest classifier (custom trained)

**Backend**
- FastAPI — REST API and WebSocket server
- Uvicorn — ASGI server
- WebSocket — real-time data streaming to frontend

**RAG Pipeline**
- ChromaDB — local vector database for knowledge retrieval
- Ollama — local LLM runtime (Llama 3.2 / Mistral)

**Frontend**
- Vanilla HTML / CSS / JavaScript
- Chart.js — real-time data visualization
- Web Notifications API — desktop alerts

---

## 📊 Model Performance

The proximity detection model was trained on a custom dataset of 243 labeled face images across two classes (`normal_distance`, `too_close`):

| Metric | Score |
|---|---|
| Test Accuracy | 100% |
| 5-Fold Cross-Validation | 95.1% ± 7.9% |
| Training samples | 194 |
| Test samples | 49 |

Despite being trained on one person's face, the model generalizes well across different users — because the underlying signal (face size relative to frame) is geometric rather than identity-specific.

---

## ✨ Features

- 📏 **Real-time proximity detection** with confidence scores
- 👁️ **Blink rate tracking** using Eye Aspect Ratio (EAR)
- 😴 **Drowsiness detection** when eyes stay closed too long
- ⏰ **20-20-20 rule break reminders**
- 📈 **Live distance history chart**
- 🔔 **Browser desktop notifications**
- 🤖 **Local AI wellness chatbot** grounded in your real-time health data
- 🔒 **100% offline** — no data ever leaves your machine

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10+
- A webcam
- [Ollama](https://ollama.com/download) installed

### 1. Clone the repository
```bash
git clone https://github.com/Akashsalian/focusGuard.git
cd focusGuard
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Pull a local LLM model
```bash
ollama pull llama3.2:3b
```

### 4. Build the RAG knowledge index
```bash
cd backend
python rag/build_index.py
```

### 5. Start Ollama
```bash
ollama serve
```

### 6. Start the backend (in a new terminal)
```bash
cd backend
python main.py
```

### 7. Open the dashboard
Open `frontend/index.html` in your browser.

---

## 🎯 Training Your Own Proximity Model (Optional)

The repo includes a pretrained model, but you can train your own:

```bash
cd backend

# 1. Add your photos to:
#    data/dataset/normal_distance/
#    data/dataset/too_close/

# 2. Extract facial landmarks
python step1_collect.py

# 3. Train the classifier
python step2_train.py
```

---

## 📁 Project Structure

```
focusguard/
├── backend/
│   ├── main.py                    # FastAPI server + WebSocket
│   ├── step1_collect.py           # Extract landmarks from training photos
│   ├── step2_train.py             # Train the Random Forest classifier
│   ├── model/                     # Trained model files (.pkl)
│   ├── modules/
│   │   ├── proximity_detector.py  # Loads model, predicts distance
│   │   ├── blink_tracker.py       # EAR-based blink/drowsiness detection
│   │   └── session_tracker.py     # Screen time & break logic
│   └── rag/
│       ├── build_index.py         # Builds ChromaDB vector index
│       ├── retriever.py           # Searches knowledge base
│       ├── chatbot.py             # RAG + LLM response generation
│       └── knowledge_base/        # Health & ergonomics documents
├── frontend/
│   ├── index.html
│   ├── css/style.css
│   └── js/main.js
└── requirements.txt
```

---

## 🔮 Future Improvements

- Posture detection using shoulder/neck landmark angles
- Stress detection via facial expression classification
- Daily/weekly health analytics dashboard
- System tray background mode
- Export wellness reports as PDF

---

## 👤 Author

**Akash Salian**
- LinkedIn: [linkedin.com/in/akash-salian-b14b7a307](https://linkedin.com/in/akash-salian-b14b7a307)
- GitHub: [@Akashsalian](https://github.com/Akashsalian)

---

## 📝 License

This project is open source and available for learning purposes.
