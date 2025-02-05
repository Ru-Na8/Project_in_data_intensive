# 4DT907 Project in data intensive systems

# Setup Guide: Client-Server Application with MLflow Integration

This guide will walk you through setting up and running the full stack application consisting of:
- Backend (Python/FastAPI)
- Frontend (Vue.js)
- MLflow Registry

## Prerequisites

Before starting, ensure you have the following installed:
- Python (3.7 or later recommended. Tested on 3.11)
- Node.js and npm
- MLflow

## 1. MLflow Setup

1. Start the MLflow server:
```bash
mlflow server --host 127.0.0.1 --port 4800
```

This will make MLflow available at `http://127.0.0.1:4800`

## 2. Backend Setup

1. Navigate to the backend directory:
```bash
cd /path/to/backend
```

2. Create and activate a Python virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows use: venv\Scripts\activate
```

3. Install dependencies (includes MLflow):
```bash
pip install -r requirements.txt
```

Note: MLflow is included in requirements.txt, so you don't need to install it separately. This will handle both the MLflow client library and server components.

4. Verify your config.py settings:
```python
MLflow_URI = "http://127.0.0.1:4800"
MODEL_URI_1 = "models:/ChampionModel@expert_score_champion"
```

5. Start the FastAPI server:
```bash
uvicorn main:app --host 0.0.0.0 --port 5000
```

The backend will be available at `http://localhost:5000`

## 3. Frontend Setup

1. Navigate to the frontend directory:
```bash
cd /path/to/frontend
```

2. Install dependencies:
```bash
npm install
```

3. Start the development server:
```bash
npm run preview
```

The frontend will be available at `http://localhost:4173`

## 4. Jupyter Notebook Configuration

When working with Jupyter notebooks, ensure you set the MLflow tracking URI:

```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:4800")
```

## Verification Steps

1. Verify MLflow is running by accessing `http://127.0.0.1:4800` in your browser
2. Verify the backend is running by accessing `http://localhost:5000` in your browser
3. Verify the frontend is running by accessing `http://localhost:4173` in your browser

## Common Issues and Troubleshooting

1. Port Conflicts: Ensure no other services are running on ports 4800, 5000, or 4173
2. MLflow Connection: If you can't connect to MLflow, verify the server is running and the URI is correctly set in both config.py and your notebooks
3. Backend Dependencies: If you encounter import errors, verify all dependencies are installed via requirements.txt
4. Frontend Build Issues: Clear npm cache and node_modules if you encounter build problems:
```bash
npm cache clean --force
rm -rf node_modules
npm install
```

## Notes

- Keep MLflow running throughout your development session
- The backend must be running for the frontend to make API calls
- Always verify the MLflow URI matches across all components (config.py and notebooks)