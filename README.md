# 💊 Medicine Dosage Predictor

A machine learning-based system that predicts **medicine, dosage, frequency, duration, and recovery time** using patient data.  
The system integrates a **FastAPI backend** with a **React frontend** to provide real-time predictions.

---

## 🚀 Features
- Predicts medicine and dosage based on patient details  
- Uses **XGBoost models** for accurate predictions  
- Handles categorical data using **Label Encoding**  
- Real-time prediction via **FastAPI API**  
- Interactive and responsive UI built with **React**  

---

## 🛠️ Tech Stack
- **Python, Pandas, NumPy**  
- **Scikit-learn, XGBoost**  
- **FastAPI (Backend)**  
- **React + Material UI (Frontend)**  

---

## 📁 Project Structure
- `backend/` → FastAPI + ML models  
- `frontend/` → React UI  
- `notebook/` → Model training  
- `dataset/` → Dataset  

---

**Backend**
```bash
uvicorn app:app --reload
Frontend
npm start
⚠️ Note:This system is a decision-support tool and not a replacement for medical professionals.
