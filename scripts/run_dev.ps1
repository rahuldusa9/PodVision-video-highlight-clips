# Start FastAPI backend and React + Vite dashboard locally
Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "uvicorn backend.app.main:app --host 127.0.0.1 --port 8000"

Write-Host "Starting React + Vite frontend on http://localhost:5173 ..."
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd frontend; npm run dev"
