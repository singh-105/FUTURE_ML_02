# 🎵 Spotify Churn Prediction System

### Internship Task 2 | End-to-End Machine Learning Project

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg) ![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg) ![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811.svg) ![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange.svg)

## 📌 Project Overview

This project is a **Customer Retention System** designed for the music streaming industry. It predicts whether a user is likely to "Churn" (stop using the service) or "Retain" (upgrade to Premium) based on their demographic and behavioral data.

The system includes:
1. **Machine Learning Model:** An XGBoost Classifier that predicts churn probability.
2. **Web Application:** A Streamlit interface for real-time predictions.
3. **BI Dashboard:** A Power BI report for business-level insights.

---

## 📸 Project Screenshots

### 1. The Interactive Web App
![Screenshot 2026-01-03 160357](https://github.com/user-attachments/assets/6ea3f653-f1d8-4c39-b3a7-04245a6899f8)

### 2. The Power BI Dashboard
![Screenshot 2026-01-03 002244](https://github.com/user-attachments/assets/b3fafe66-4d5c-4089-ae79-d305f2d16092)

---

## 🛠️ Tech Stack

* **Language:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** XGBoost, Scikit-Learn (LabelEncoding)
* **Web Framework:** Streamlit
* **Visualization:** Power BI, Matplotlib

---

## 🧠 Model Logic & Methodology

Since real-time "deletion" data was unavailable, this project uses a **Proxy Target**:

* **Target Variable:** `premium_sub_willingness`
* **Logic:**
  * **Yes (1) → Low Churn Risk:** User is willing to pay, indicating high commitment.
  * **No (0) → High Churn Risk:** User is unwilling to commit, indicating potential stagnation or switching to competitors.

**Key Features Used:**
* **Demographics:** Age, Gender.
* **Behavioral:** Listening Context (e.g., Workout, Study), Time Slot (Morning/Night), Usage Duration.

---

## 📂 Project Structure

```bash
Spotify_Churn_Project/
├── data/
│   └── Spotify_data.csv       # Original Dataset
├── models/
│   ├── churn_model.pkl        # Trained XGBoost Model
│   └── encoders.pkl           # Label Encoders
├── outputs/
│   └── power_bi_data.csv      # Data generated for Power BI
├── src/
│   └── train_model.py         # Script to train and save the model
├── app.py                     # Streamlit Web Application
├── requirements.txt           # List of dependencies
└── README.md                  # Project Documentation
```

---

## 👨‍💻 About the Developer

Built by **Harsh M Singh** — B.Tech CSE (Data Science), Lokmanya Tilak College of Engineering, Mumbai.

- 🔗 GitHub: [github.com/singh-105](https://github.com/singh-105)
- 💼 AI Intern @ Deep Cytes

Feel free to connect, star the repo, or open an issue!
