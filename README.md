# 🪖 SafetyVision AI - Construction Site Safety Monitor
 
Helmet detection system for construction sites using **YOLOv8** and **Streamlit**. Upload a site image and the model detects workers and helmets, so you can quickly spot workers without head protection.
 
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://safetyvision-helmet-detection.onrender.com)
 
## 🚀 Live Demo
 
👉 **[Try SafetyVision AI - Helmet Detection](https://safetyvision-helmet-detection.onrender.com)**
 
> ⏳ The app is hosted on Render's free tier, so the first load can take 30-60 seconds while the server wakes up.
 
![SafetyVision AI Screenshot](assets/screenshot.png)
 
🎥 **Demo video:** [Watch here](assets/demo.mp4)
 
## 📋 Features
 
- Upload construction site images (JPG/PNG)
- YOLOv8 detects helmets and workers with fast inference
- Shows helmet count and person count
- Highlights workers without helmets
- Side-by-side view of original vs detection output
 
## 🛠 Tech Stack
 
- **Python 3.11**
- **YOLOv8** (Ultralytics) - Object Detection
- **Streamlit** - Web Interface
- **OpenCV** - Image Processing
- **Render** - Deployment
 
## 📁 Project Structure
 
```
safetyvision-helmet-detection/
├── src/                 # Helper modules
├── assets/              # Screenshot and demo video
├── streamlit_app.py     # Main Streamlit app (entry point)
├── app.py               # Alternate app version
├── app_simple.py        # Simplified app version
├── test.py              # Quick model test script
├── best.pt              # Trained YOLOv8 weights
├── requirements.txt     # Python dependencies
└── .python-version      # Python version
```
 
## ⚙️ Installation & Usage
 
```bash
# 1. Clone the repository
git clone https://github.com/zaheenahmad78/safetyvision-helmet-detection.git
cd safetyvision-helmet-detection
 
# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
 
# 3. Install dependencies
pip install -r requirements.txt
 
# 4. Run the app
streamlit run streamlit_app.py
```
 
Then open `http://localhost:8501` in your browser and upload an image.
 
## 🧠 Model Details
 
| Item | Details |
|------|---------|
| Architecture | YOLOv8 (Ultralytics) |
| Weights | `best.pt` |
| Classes | `helmet`, `person` *(update if different)* |
| Dataset | *Add dataset name/source here* |
| Image size | *e.g. 640x640* |
| Epochs | *Add number here* |
 
### Results
 
| Metric | Value |
|--------|-------|
| mAP@0.5 | *add* |
| Precision | *add* |
| Recall | *add* |
 
## ⚠️ Limitations
 
- Works on still images only (no live video/webcam yet)
- Accuracy drops in low light, heavy occlusion or very small/distant workers
- Detects helmets only, not other PPE (vests, gloves, goggles)
 
## 🔮 Future Improvements
 
- Live webcam / video stream support
- Detection of other PPE (safety vests, gloves)
- Alerts for safety violations
 
## 👤 Author
 
**Zaheen Ahmad** - [GitHub](https://github.com/zaheenahmad78)
 
## 📄 License
 
This project is licensed under the MIT License. *(Add a `LICENSE` file to the repo.)*
 
