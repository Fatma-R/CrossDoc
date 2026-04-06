# CrossDoc

CrossDoc is a small local RAG app for comparing two PDF documents and answering one question across both.

You upload two PDFs, ask a comparison question, and the app:
- extracts text from both documents
- splits and chunks the content
- embeds the chunks
- retrieves the most relevant evidence from each document
- generates a grounded comparison answer

The response includes:
- the question
- the generated answer
- the retrieved context for `doc1` and `doc2`

## Stack

- FastAPI
- PyMuPDF
- spaCy sentencizer
- sentence-transformers
- Qwen2.5 Instruct

## Run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Then open:

```text
http://127.0.0.1:8000/
```
