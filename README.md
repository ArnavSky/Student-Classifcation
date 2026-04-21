# 🎓 Student Performance Classifier — Web App

A Flask web app that predicts student academic performance (Low / Medium / High) using a **Random Forest** model trained on the Portuguese student dataset.

---

## 📁 Project Structure

```
student-performance-app/
├── app.py               ← Flask backend + model training
├── student_data.csv     ← ⚠️ YOU MUST ADD THIS FILE
├── requirements.txt     ← Python dependencies
├── render.yaml          ← Deploy config for Render.com
├── model.pkl            ← Auto-generated on first run
└── templates/
    └── index.html       ← Beautiful frontend UI
```

---

## 🚀 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place your dataset
#    Copy student_data.csv into this folder

# 3. Run the app
python app.py

# 4. Open browser
#    http://localhost:5000
```

---

## ☁️ Deploy to Render (Free Hosting)

1. Push this folder to a **GitHub repository**
2. Go to [render.com](https://render.com) → New → Web Service
3. Connect your GitHub repo
4. Render auto-detects `render.yaml` and deploys!

> ⚠️ **Important**: `student_data.csv` must be in the repo. Add it before pushing.

---

## 🔌 API Endpoints

| Method | Endpoint    | Description                        |
|--------|-------------|------------------------------------|
| GET    | `/`         | Serves the web UI                  |
| POST   | `/predict`  | Returns prediction + probabilities |
| POST   | `/retrain`  | Retrains the model from CSV        |

### `/predict` — Example Request

```json
POST /predict
Content-Type: application/json

{
  "absences":  4,
  "studytime": 2,
  "G1":        12,
  "G2":        13,
  "failures":  0,
  "freetime":  3,
  "goout":     3,
  "health":    4
}
```

### Response

```json
{
  "prediction": "High",
  "probabilities": {
    "High":   82.3,
    "Medium": 15.1,
    "Low":     2.6
  }
}
```

---

## 🧠 Model Details

- **Algorithm**: Random Forest (100 trees, max_depth=10)
- **Features**: absences, studytime, G1, G2, failures, freetime, goout, health
- **Target**: Performance class (Low / Medium / High) based on G3 grade
- **Model is auto-trained** on first run and cached to `model.pkl`
