PROJECT: Fish Disease Detection System

==============================
STEP 1: Install Python packages
==============================
pip install -r requirements.txt

==============================
STEP 2: Run Backend
==============================
cd backend
python -m uvicorn main:app --reload

Backend runs at:
http://127.0.0.1:8000

==============================
STEP 3: Run Frontend
==============================
cd frontend
npm install
npm start

Frontend runs at:
http://localhost:3000

==============================
IMPORTANT NOTES
==============================
- Do NOT delete best_fish_model.pth
- Make sure backend runs BEFORE frontend