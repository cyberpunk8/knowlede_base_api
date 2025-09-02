import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from pydantic import BaseModel
from typing import List

from . import models, processing, db

# --- 1. App and Folder Setup ---
app = FastAPI(title="Knowledge Base API", version="1.0.0")

# Define folder names relative to the main project directory
folders = {
    "urls": "input_urls",
    "images": "input_images",
    "pdfs": "input_pdfs",
    "processed": "processed_text"
}
for folder in folders.values():
    if not os.path.exists(folder):
        os.makedirs(folder)

# --- 2. Load Models on Startup ---
@app.on_event("startup")
async def startup_event():
    image_model, image_processor, embedding_model = models.load_ai_models()
    app.state.preprocessor = processing.Preprocessor(image_model, image_processor, models.DEVICE, folders)
    app.state.db_manager = db.VectorDBManager(embedding_model, folders["processed"])

# --- 3. API Endpoints ---
class URLList(BaseModel): urls: List[str]

@app.get("/")
def health_check():
    return {"status": "ok", "message": "API is running."}

@app.post("/upload/pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    path = os.path.join(folders["pdfs"], file.filename)
    with open(path, "wb") as buffer: shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "PDF received"}

@app.post("/upload/image/")
async def upload_image(file: UploadFile = File(...)):
    if models.DEVICE != "cuda": raise HTTPException(status_code=400, detail="Image processing requires a GPU")
    path = os.path.join(folders["images"], file.filename)
    with open(path, "wb") as buffer: shutil.copyfileobj(file.file, buffer)
    return {"filename": file.filename, "status": "Image received"}

@app.post("/upload/urls/")
async def upload_urls(url_list: URLList, filename: str = "urls.txt"):
    path = os.path.join(folders["urls"], filename)
    with open(path, "w") as f:
        for url in url_list.urls: f.write(f"{url}\n")
    return {"filename": filename, "status": "URL list received"}

@app.post("/process-and-sync/")
async def process_and_sync(request: Request):
    return {
        "preprocessing": request.app.state.preprocessor.process_inputs(),
        "syncing": request.app.state.db_manager.sync()
    }

@app.get("/search/")
async def search_database(request: Request, query: str, n_results: int = 3):
    if not query: raise HTTPException(status_code=400, detail="Query is empty.")
    return {"query": query, "results": request.app.state.db_manager.search(query=query, n_results=n_results)}
