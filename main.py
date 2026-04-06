from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from rag import (
    EMBEDDING_MODEL_ID,
    LLM_MODEL_ID,
    ask_comparison,
    build_sentencizer,
    get_device,
    load_embedding_model,
    load_llm,
)

BASE_DIR = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = get_device()
    app.state.device = device
    app.state.nlp = build_sentencizer()
    app.state.embedding_model = load_embedding_model(EMBEDDING_MODEL_ID, device)
    app.state.tokenizer, app.state.llm_model = load_llm(LLM_MODEL_ID, device)
    yield


app = FastAPI(
    title="CrossDoc RAG Comparison API",
    description="Upload 2 PDFs and ask 1 grounded comparison question across both documents.",
    lifespan=lifespan,
)


@app.get("/")
def read_root():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/styles.css")
def read_styles():
    return FileResponse(BASE_DIR / "styles.css")


@app.post("/compare")
async def compare_documents(
    question: str = Form(...),
    file1: UploadFile = File(...),
    file2: UploadFile = File(...),
):
    if not file1.filename or not file2.filename:
        raise HTTPException(status_code=400, detail="Both uploaded files must have a filename.")

    if not file1.filename.lower().endswith(".pdf") or not file2.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Both uploaded files must be PDFs.")

    pdf_bytes_1 = await file1.read()
    pdf_bytes_2 = await file2.read()

    try:
        return ask_comparison(
            query=question,
            pdf_bytes_1=pdf_bytes_1,
            filename_1=file1.filename,
            pdf_bytes_2=pdf_bytes_2,
            filename_2=file2.filename,
            nlp=app.state.nlp,
            embedding_model=app.state.embedding_model,
            tokenizer=app.state.tokenizer,
            llm_model=app.state.llm_model,
            device=app.state.device,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
