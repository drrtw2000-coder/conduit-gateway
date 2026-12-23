@echo off
REM Activate the virtual environment, then launch:
call .venv\Scripts\activate
uvicorn edge.app:app --host 127.0.0.1 --port 1338 --reload
