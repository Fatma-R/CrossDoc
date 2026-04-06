import re
from typing import Any, cast

import fitz
import torch
from sentence_transformers import SentenceTransformer, util
from spacy.lang.en import English
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils.import_utils import is_flash_attn_2_available


CHUNK_SIZE = 5
MIN_TOKEN_LENGTH = 20
EMBEDDING_MODEL_ID = "all-mpnet-base-v2"
EMBEDDING_BATCH_SIZE = 32
TOP_K_RESULTS_PER_DOC = 3
MIN_RETRIEVAL_SCORE = 0.3
LLM_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
GENERATION_MAX_NEW_TOKENS = 512
GENERATION_TEMPERATURE = 0.1


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_sentencizer() -> English:
    nlp = English()
    nlp.add_pipe("sentencizer")
    return nlp


def load_embedding_model(model_id: str, device: str) -> SentenceTransformer:
    return SentenceTransformer(model_name_or_path=model_id, device=device)


def load_llm(model_id: str, device: str) -> tuple[Any, Any]:
    attn = (
        "flash_attention_2"
        if is_flash_attn_2_available()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
        else "sdpa"
    )

    dtype = torch.float16 if device == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation=attn,
    ).to(device)
    return tokenizer, model


def clean_text(text: str) -> str:
    return text.replace("\n", " ").strip()


def load_pdf_pages(pdf_bytes: bytes, filename: str, doc_id: str, page_offset: int = 0) -> list[dict]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []

    for page_number in range(len(doc)):
        page = doc.load_page(page_number)
        text = clean_text(page.get_text())
        pages.append(
            {
                "doc_id": doc_id,
                "source_file": filename,
                "page_number": page_number - page_offset,
                "page_char_count": len(text),
                "page_word_count": len(text.split()),
                "page_sentence_count_raw": len(text.split(". ")),
                "page_token_count": len(text) / 4,
                "text": text,
            }
        )

    return pages


def split_pages_into_sentences(pages: list[dict], nlp: English) -> list[dict]:
    for page in pages:
        page["sentences"] = [str(s) for s in nlp(page["text"]).sents]
        page["page_sentence_count_spacy"] = len(page["sentences"])
    return pages


def split_list(input_list: list, chunk_size: int) -> list[list]:
    return [input_list[i : i + chunk_size] for i in range(0, len(input_list), chunk_size)]


def build_chunks(pages: list[dict], chunk_size: int) -> list[dict]:
    chunks = []

    for page in pages:
        for chunk_index, sentence_group in enumerate(split_list(page["sentences"], chunk_size)):
            joined = " ".join(sentence_group).replace("  ", " ").strip()
            joined = re.sub(r"\.([A-Z])", r". \1", joined)
            chunks.append(
                {
                    "doc_id": page["doc_id"],
                    "source_file": page["source_file"],
                    "page_number": page["page_number"],
                    "chunk_id": f'{page["doc_id"]}_p{page["page_number"]}_c{chunk_index}',
                    "sentence_chunk": joined,
                    "chunk_char_count": len(joined),
                    "chunk_word_count": len(joined.split()),
                    "chunk_token_count": len(joined) / 4,
                }
            )

    return chunks


def filter_short_chunks(chunks: list[dict], min_tokens: int) -> list[dict]:
    return [chunk for chunk in chunks if chunk["chunk_token_count"] > min_tokens]


def embed_chunks(chunks: list[dict], model: SentenceTransformer, batch_size: int) -> torch.Tensor:
    texts = [chunk["sentence_chunk"] for chunk in chunks]
    return model.encode(texts, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=False)


def compute_similarity_scores(
    query: str,
    embeddings: torch.Tensor,
    model: SentenceTransformer,
) -> torch.Tensor:
    query_embedding = model.encode(query, convert_to_tensor=True)
    return util.dot_score(query_embedding, embeddings)[0]


def retrieve_from_scores_for_doc(
    scores: torch.Tensor,
    chunks: list[dict],
    doc_id: str,
    top_k: int = TOP_K_RESULTS_PER_DOC,
    min_score: float = MIN_RETRIEVAL_SCORE,
) -> list[dict]:
    doc_indices = [i for i, chunk in enumerate(chunks) if chunk["doc_id"] == doc_id]
    if not doc_indices:
        return []

    index_tensor = torch.tensor(doc_indices, device=scores.device, dtype=torch.long)
    doc_scores = torch.index_select(scores, 0, index_tensor)

    k = min(top_k, len(doc_indices))
    top_scores, top_positions = torch.topk(doc_scores, k=k)

    results = []
    for score, pos in zip(top_scores, top_positions):
        score_value = float(score.item())
        if score_value < min_score:
            continue

        global_idx = doc_indices[cast(int, pos.item())]
        chunk = dict(chunks[global_idx])
        chunk["score"] = score_value
        chunk["global_idx"] = global_idx
        results.append(chunk)

    return results


def format_prompt(
    query: str,
    doc1_items: list[dict],
    doc2_items: list[dict],
    tokenizer,
    doc1_label: str = "doc1",
    doc2_label: str = "doc2",
) -> str:
    def render_context(items: list[dict]) -> str:
        if not items:
            return "- No relevant evidence retrieved."

        return "\n".join(
            f'- [page {item["page_number"]} | {item["source_file"]}] {item["sentence_chunk"]}'
            for item in items
        )

    doc1_context = render_context(doc1_items)
    doc2_context = render_context(doc2_items)

    prompt_body = f"""You are comparing exactly two documents.

Answer the user's question using only the provided evidence.

Important rules:
- Keep the two documents clearly separated.
- If both documents support the same point, explain what each one says.
- If only one document mentions the point, say that clearly.
- If the documents conflict, state the disagreement clearly.
- If a document is missing the relevant point, say that clearly.
- If the provided evidence does not support the claim, say that clearly.
- Use grounded comparison language like same, different, missing, or unsupported when appropriate.
- Do not invent facts.
- Be explicit about which document supports each statement.
- When available, mention page numbers.

Question:
{query}

Evidence from {doc1_label}:
{doc1_context}

Evidence from {doc2_label}:
{doc2_context}

Give the response in this structure:

Answer:
<direct comparison answer>

Evidence summary:
- {doc1_label}: <what this document says>
- {doc2_label}: <what this document says>

Conclusion:
<same / different / missing / unsupported>
"""

    return tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt_body}],
        tokenize=False,
        add_generation_prompt=True,
    )


def generate_answer(
    prompt: str,
    tokenizer,
    model,
    device: str,
    max_new_tokens: int = GENERATION_MAX_NEW_TOKENS,
    temperature: float = GENERATION_TEMPERATURE,
) -> str:
    model_inputs = tokenizer(prompt, return_tensors="pt").to(device)
    num_prompt_tokens = model_inputs["input_ids"].shape[1]

    with torch.inference_mode():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0][num_prompt_tokens:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


def prepare_chunks(pdf_bytes_1: bytes, filename_1: str, pdf_bytes_2: bytes, filename_2: str, nlp: English) -> list[dict]:
    pages_and_texts = []
    pages_and_texts.extend(load_pdf_pages(pdf_bytes_1, filename_1, "doc1"))
    pages_and_texts.extend(load_pdf_pages(pdf_bytes_2, filename_2, "doc2"))
    pages_and_texts = split_pages_into_sentences(pages_and_texts, nlp)

    pages_and_chunks = build_chunks(pages_and_texts, chunk_size=CHUNK_SIZE)
    return filter_short_chunks(pages_and_chunks, min_tokens=MIN_TOKEN_LENGTH)


def ask_comparison(
    query: str,
    pdf_bytes_1: bytes,
    filename_1: str,
    pdf_bytes_2: bytes,
    filename_2: str,
    nlp: English,
    embedding_model: SentenceTransformer,
    tokenizer,
    llm_model,
    device: str,
    top_k_per_doc: int = TOP_K_RESULTS_PER_DOC,
    min_score: float = MIN_RETRIEVAL_SCORE,
    max_new_tokens: int = GENERATION_MAX_NEW_TOKENS,
    temperature: float = GENERATION_TEMPERATURE,
) -> dict:
    pages_and_chunks = prepare_chunks(pdf_bytes_1, filename_1, pdf_bytes_2, filename_2, nlp)

    if not pages_and_chunks:
        raise ValueError("No usable text chunks were created from the uploaded PDFs.")

    embeddings = embed_chunks(pages_and_chunks, embedding_model, EMBEDDING_BATCH_SIZE)
    scores = compute_similarity_scores(query, embeddings, embedding_model)

    doc1_items = retrieve_from_scores_for_doc(
        scores=scores,
        chunks=pages_and_chunks,
        doc_id="doc1",
        top_k=top_k_per_doc,
        min_score=min_score,
    )
    doc2_items = retrieve_from_scores_for_doc(
        scores=scores,
        chunks=pages_and_chunks,
        doc_id="doc2",
        top_k=top_k_per_doc,
        min_score=min_score,
    )

    if not doc1_items and not doc2_items:
        return {
            "question": query,
            "answer": "insufficient evidence to compare",
            "context": {
                "doc1": [],
                "doc2": [],
            },
        }

    prompt = format_prompt(
        query=query,
        doc1_items=doc1_items,
        doc2_items=doc2_items,
        tokenizer=tokenizer,
        doc1_label="doc1",
        doc2_label="doc2",
    )

    answer = generate_answer(
        prompt=prompt,
        tokenizer=tokenizer,
        model=llm_model,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    return {
        "question": query,
        "answer": answer,
        "context": {
            "doc1": doc1_items,
            "doc2": doc2_items,
        },
    }
