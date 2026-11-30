import json
import os
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Generator, List, Tuple

import gradio as gr
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Налаштування шляхів
BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
# Зберігаємо індекс FAISS у системній тимчасовій папці (без кирилиці в шляху для Windows)
INDEX_DIR = Path(tempfile.gettempdir()) / "mkr1_faiss_index"
EVIDENCE_DIR = BASE_DIR.parent / "evidence"
LOG_FILE = EVIDENCE_DIR / "query_logs.jsonl"

# Параметри моделей
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

SYSTEM_PROMPT = """Ти — персональний асистент для пошуку інформації у конспектах лекцій.
Відповідай УКРАЇНСЬКОЮ мовою, чітко, структуровано та ВИКЛЮЧНО на основі наданих нижче фрагментів конспектів.
Правила:
1. Не вигадуй факти, визначення або команди, яких немає в наданому контексті.
2. Якщо у фрагментах немає відповіді на запитання, чесно напиши: "У завантажених конспектах цієї інформації не знайдено."
3. Посилайся на назви файлів-джерел у тексті відповіді, якщо це доречно.

Контекст із конспектів:
{context}
"""


def ensure_sample_docs() -> None:
    """Створює демонстраційний конспект, якщо папка docs/ порожня."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    if list(DOCS_DIR.glob("*.*")):
        return

    sample_1 = DOCS_DIR / "lecture_01_sample.md"
    sample_1.write_text(
        "# Демонстраційний конспект\n\n"
        "Додайте ваші файли лекцій у форматі .md, .txt або .pdf у папку solution/docs/ "
        "та натисніть «Переіндексувати docs/».\n",
        encoding="utf-8",
    )


def load_documents() -> List[Document]:
    """Завантажує .txt, .md та .pdf документи з папки docs/."""
    ensure_sample_docs()
    docs: List[Document] = []

    for file_path in sorted(DOCS_DIR.iterdir()):
        if not file_path.is_file():
            continue
        suffix = file_path.suffix.lower()
        try:
            if suffix in {".txt", ".md"}:
                loader = TextLoader(str(file_path), encoding="utf-8")
                loaded = loader.load()
            elif suffix == ".pdf":
                loader = PyPDFLoader(str(file_path))
                loaded = loader.load()
            else:
                continue

            for doc in loaded:
                doc.metadata["source_name"] = file_path.name
            docs.extend(loaded)
        except Exception as exc:
            print(f"[WARN] Не вдалося прочитати {file_path.name}: {exc}")

    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    """Розбиває документи на чанки з перекриттям."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


class HybridRAGAssistant:
    def __init__(self) -> None:
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.llm = ChatOllama(
            model=LLM_MODEL,
            base_url=OLLAMA_URL,
            temperature=0.1,
            reasoning=False,
            num_ctx=2048,
            num_predict=450,
        )
        self.chunks: List[Document] = []
        self.vectorstore: FAISS | None = None
        self.bm25: BM25Retriever | None = None
        self.build_or_load_index(force_rebuild=False)

    def build_or_load_index(self, force_rebuild: bool = False) -> str:
        raw_docs = load_documents()
        if not raw_docs:
            return "Папка docs/ порожня. Додайте .md, .txt або .pdf конспекти."

        self.chunks = split_documents(raw_docs)

        if INDEX_DIR.exists() and not force_rebuild:
            self.vectorstore = FAISS.load_local(
                str(INDEX_DIR),
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        else:
            self.vectorstore = FAISS.from_documents(self.chunks, self.embeddings)
            INDEX_DIR.mkdir(parents=True, exist_ok=True)
            self.vectorstore.save_local(str(INDEX_DIR))

        self.bm25 = BM25Retriever.from_documents(self.chunks)
        self.bm25.k = 4

        unique_files = sorted({d.metadata.get("source_name", "unknown") for d in raw_docs})
        return (
            f"Індекс готовий: {len(unique_files)} файл(ів), "
            f"{len(self.chunks)} фрагментів. Модель: `{LLM_MODEL}`."
        )

    def hybrid_retrieve(self, query: str, top_k: int = 4) -> List[Document]:
        """Об'єднує результати FAISS та BM25 методом Reciprocal Rank Fusion (RRF)."""
        if not self.vectorstore or not self.bm25:
            return []

        dense_docs = self.vectorstore.similarity_search(query, k=top_k)
        sparse_docs = self.bm25.invoke(query)[:top_k]

        rrf_scores = {}
        doc_map = {}
        k_const = 60

        for rank, doc in enumerate(dense_docs):
            key = (doc.metadata.get("source_name"), doc.page_content)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k_const + rank + 1)

        for rank, doc in enumerate(sparse_docs):
            key = (doc.metadata.get("source_name"), doc.page_content)
            doc_map[key] = doc
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (k_const + rank + 1)

        ranked_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
        return [doc_map[k] for k in ranked_keys[:top_k]]

    def log_interaction(
        self,
        query: str,
        answer: str,
        sources: List[str],
        elapsed_sec: float,
    ) -> None:
        """Автоматично зберігає доказ використання у evidence/query_logs.jsonl."""
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "model": LLM_MODEL,
            "query": query,
            "sources": sources,
            "latency_sec": round(elapsed_sec, 2),
            "answer_preview": answer[:300],
        }
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def answer_query(
        self, query: str, top_k: int = 4
    ) -> Generator[Tuple[str, object], None, None]:
        query = (query or "").strip()
        if not query:
            yield "Введіть запитання по конспектах.", ""
            return

        total_start = time.perf_counter()

        # Етап 1: Пошук релевантних фрагментів
        yield "🔍 **Етап 1/2:** Пошук релевантних фрагментів (FAISS + BM25)...", ""
        retrieved = self.hybrid_retrieve(query, top_k=top_k)

        if not retrieved:
            yield "Не знайдено релевантних фрагментів у базі конспектів.", ""
            return

        context_blocks = []
        sources_markdown = []
        used_files = []

        for idx, doc in enumerate(retrieved, start=1):
            src = doc.metadata.get("source_name", "unknown")
            page = doc.metadata.get("page")
            loc = f"{src} (стор. {page + 1})" if isinstance(page, int) else src
            used_files.append(loc)

            snippet = doc.page_content.strip().replace("\n", " ")
            context_blocks.append(f"[Джерело {idx}: {loc}]\n{doc.page_content.strip()}")
            sources_markdown.append(f"**{idx}. `{loc}`**\n> {snippet[:260]}...")

        sources_text = "\n\n".join(sources_markdown)
        prompt = SYSTEM_PROMPT.format(context="\n\n---\n\n".join(context_blocks))

        # Один раз виводимо знайдені цитати в праву колонку
        yield (
            f"⏳ **Етап 2/2:** Генерація відповіді моделлю `{LLM_MODEL}` — **`0.0 с`**",
            sources_text,
        )

        # Етап 2: Генерація у фоновому потоці з точним секундоміром
        result_holder: dict = {"text": None}

        def run_llm() -> None:
            try:
                response = self.llm.invoke(
                    [
                        ("system", prompt),
                        ("human", query),
                    ]
                )
                result_holder["text"] = response.content
            except Exception as exc:
                result_holder["text"] = (
                    f"Помилка звернення до Ollama ({OLLAMA_URL}, модель `{LLM_MODEL}`): {exc}\n\n"
                    "Переконайтеся, що сервер Ollama запущено (`ollama serve`) і модель завантажена."
                )

        llm_start = time.perf_counter()
        worker = threading.Thread(target=run_llm, daemon=True)
        worker.start()

        while worker.is_alive():
            elapsed_llm = time.perf_counter() - llm_start
            yield (
                f"⏳ **Етап 2/2:** Генерація відповіді моделлю `{LLM_MODEL}` — **`{elapsed_llm:.1f} с`**",
                gr.skip(),
            )
            time.sleep(0.25)

        total_elapsed = time.perf_counter() - total_start
        answer_text = result_holder["text"] or "Порожня відповідь від моделі."
        unique_sources = list(dict.fromkeys(used_files))
        self.log_interaction(query, answer_text, unique_sources, total_elapsed)

        footer = f"\n\n---\n*Готово за **{total_elapsed:.2f} с** | Записано в `evidence/query_logs.jsonl`*"
        yield answer_text + footer, gr.skip()


assistant = HybridRAGAssistant()


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="RAG-помічник для конспектів лекцій") as demo:
        gr.Markdown("# RAG-помічник для пошуку по конспектах лекцій")
        gr.Markdown(
            "Гібридний пошук (**FAISS + BM25**) + локальна LLM (**Ollama**). "
            "Кожен запит автоматично логується у `evidence/query_logs.jsonl`."
        )

        with gr.Row():
            status_box = gr.Markdown(assistant.build_or_load_index(force_rebuild=False))
            rebuild_btn = gr.Button("Переіндексувати docs/", size="sm")

        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Запитання по лекціях",
                    placeholder="Наприклад: Як лінійна модель мінімізує функцію втрат MSE?",
                    lines=2,
                )
                top_k_slider = gr.Slider(
                    minimum=2,
                    maximum=6,
                    value=4,
                    step=1,
                    label="Кількість фрагментів контексту (Top-K)",
                )
                ask_btn = gr.Button("Знайти відповідь", variant="primary")

                answer_output = gr.Markdown(label="Відповідь")

            with gr.Column(scale=1):
                sources_output = gr.Markdown(label="Знайдені джерела та цитати")

        gr.Examples(
            examples=[
                ["Як лінійна модель мінімізує функцію втрат MSE за допомогою градієнтного спуску?"],
                ["Що таке витік даних (data leakage) при попередній обробці?"],
                ["Що таке KV-кеш у трансформерах і навіщо він потрібен?"],
                ["Чим вузол злиття (merge) відрізняється від вузла з'єднання (join)?"],
                ["Для чого потрібен псевдостан історії (history) у діаграмі станів?"],
            ],
            inputs=query_input,
        )

        ask_btn.click(
            fn=assistant.answer_query,
            inputs=[query_input, top_k_slider],
            outputs=[answer_output, sources_output],
        )
        query_input.submit(
            fn=assistant.answer_query,
            inputs=[query_input, top_k_slider],
            outputs=[answer_output, sources_output],
        )
        rebuild_btn.click(
            fn=lambda: assistant.build_or_load_index(force_rebuild=True),
            inputs=[],
            outputs=[status_box],
        )

    return demo


if __name__ == "__main__":
    app = build_ui()
    app.queue()
    app.launch(server_name="127.0.0.1", server_port=7860)