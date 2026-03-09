import os
import json
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI()
RESULTS_DIR = "./results"

def get_latest_result():
    json_path = os.path.join(RESULTS_DIR, "docbench_results.json")
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            return json.load(f)
    return None

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    html_path = os.path.join(RESULTS_DIR, "docbench_report.html")
    if os.path.exists(html_path):
        with open(html_path, "r") as f:
            return HTMLResponse(content=f.read(), status_code=200)
    return HTMLResponse(content="<h1>No report found</h1><p>Run a benchmark first.</p>", status_code=404)

@app.get("/api/results")
async def get_results():
    res = get_latest_result()
    if res:
        return JSONResponse(content=res)
    return JSONResponse(content={"error": "No results found"}, status_code=404)

def run_server(results_dir: str = "./results", port: int = 8080):
    global RESULTS_DIR
    RESULTS_DIR = results_dir
    print(f"Starting server at http://localhost:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
