from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .inference import ModelStore

BASE = Path(__file__).resolve().parent
store = ModelStore()


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    yield


app = FastAPI(title="Income API", version="1.0.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


class PredictRequest(BaseModel):
    values: dict[str, Any]


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": list(store.bundles)}


@app.get("/api/tasks")
def tasks():
    return store.tasks()


@app.get("/api/schema/{task}")
def schema(task: str):
    try:
        return store.schema(task)
    except KeyError:
        raise HTTPException(404, f"Unknown task '{task}'")


@app.post("/api/predict/{task}")
def predict(task: str, req: PredictRequest):
    try:
        return store.predict(task, req.values)
    except KeyError:
        raise HTTPException(404, f"Unknown task '{task}'")
    except ValueError as e:
        raise HTTPException(422, str(e))
