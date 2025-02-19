# MLflow Model Registry Application

[![Python](https://img.shields.io/badge/python-3.13.2-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.8-00a393.svg)](https://fastapi.tiangolo.com/)
[![Vue.js](https://img.shields.io/badge/vuejs-3.5.13-%2335495e.svg)](https://vuejs.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.20.1-%23d9ead3.svg)](https://mlflow.org/)
[![Node.js](https://img.shields.io/badge/Node.js-22.13.1-339933.svg)](https://nodejs.org/)
[![npm](https://img.shields.io/badge/npm-10.9.2-CB3837.svg)](https://www.npmjs.com/)

A full-stack application for making ML model predictions using models registered in MLflow, featuring a FastAPI backend and Vue.js frontend.

> **Note:** For an in-depth explanation of our system architecture, coding conventions, testing strategies, API design, security practices, and development workflow, please refer to our GitLab Wiki:  
> [Design-and-Coding-Rules-Summary](Design-and-Coding-Rules-Summary)

---

## 🚀 Quick Start

```bash
# 1. Start MLflow Server
mlflow server --host 127.0.0.1 --port 4800

# 2. Set up Backend
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install ".[dev]"
uvicorn main:app --host 0.0.0.0 --port 5000

# 3. Set up Frontend
cd frontend
npm install
npm run build
npm run preview or npm run dev
```

Visit:
- **Frontend:** [http://localhost:4173](http://localhost:4173)
- **Backend:** [http://localhost:5000](http://localhost:5000)
- **MLflow UI:** [http://127.0.0.1:4800](http://127.0.0.1:4800)

---

## 📋 Requirements

### Backend
- **Python 3.11**
- **Key dependencies** (all included in `pyproject.toml`):
  - FastAPI 0.115.8
  - MLflow 2.20.1
  - uvicorn 0.34.0
  - python-multipart 0.0.20

### Frontend
- **Node.js 22.13.1**
- **npm 10.9.2**
- **Vue.js 3.5.13**

---

## 🔧 Detailed Setup

### MLflow Configuration

The MLflow server needs to be running before starting the application:

```bash
mlflow server --host 127.0.0.1 --port 4800
```

Configuration in `config.py`:
```python
MLflow_URI = "http://127.0.0.1:4800"
MODEL_URI_1 = "models:/ChampionModel@expert_score_champion"
```

### Backend Setup

1. **Create and activate virtual environment:**
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate  # Windows: venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```bash
   pip install ".[dev]"
   ```
3. **Start the FastAPI server:**
   ```bash
   uvicorn main:app --host 0.0.0.0 --port 500
   ```
   or run `src/app.py`

### Frontend Setup

1. **Install dependencies:**
   ```bash
   cd frontend
   npm install
   ```
2. **Start development server:**
   ```bash
   npm run preview
   ```

### Jupyter Notebook Integration

Set MLflow tracking URI in your notebooks:
```python
import mlflow
mlflow.set_tracking_uri("http://127.0.0.1:4800")
```

---

## 🔍 Verification

1. **MLflow UI** should be accessible at `http://127.0.0.1:4800`
2. **Backend API** should be accessible at `http://localhost:5000`
3. **Frontend** should be accessible at `http://localhost:4173`

---

## 🛠 Troubleshooting

### Common Issues

1. **Port Conflicts**
   - Ensure ports **4800, 5000,** and **4173** are available.
   - Check for other services using these ports.

2. **MLflow Connection Issues**
   - Verify the MLflow server is running.
   - Check URI configuration in `config.py`.
   - Ensure consistent URIs across all components.

3. **Backend Issues**
   - Verify all dependencies are installed.
   - Check Python version compatibility.
   - Ensure the virtual environment is activated.

4. **Frontend Issues**
   - Clear npm cache if needed:
     ```bash
     npm cache clean --force
     rm -rf node_modules
     npm install
     ```
   - Check URI configuration in `config.js`.

---

## 📝 Development Notes

- **MLflow Server:** Must remain running during development.
- **Backend Dependency:** Ensure the virtual environment is activated before running commands.
- **Frontend:** If issues arise, clear the npm cache or reinstall dependencies.
- For additional details on coding standards, linters and development workflow, please check our GitLab Wiki:  
  [Design-and-Coding-Rules-Summary](https://gitlab.lnu.se/fe222rh/Project_in_data_intensive/-/wikis/home)

---

## 🤝 Contributing

*For detailed guidelines on commit message conventions, branch naming, and versioning, please refer to our GitLab Wiki:  
[Design-and-Coding-Rules-Summary](https://gitlab.lnu.se/fe222rh/Project_in_data_intensive/-/wikis/home)*

---