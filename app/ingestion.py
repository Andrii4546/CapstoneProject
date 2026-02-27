"""Data ingestion: PDF and MP4 (transcription via Whisper) from local directory."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from app.config import DATA_DIR


def load_pdf(path: Path) -> list[Document]:
    """Load a single PDF and return LangChain documents (one per page)."""
    print(f"  Loading PDF: {path.name} ...")
    loader = PyPDFLoader(str(path))
    docs = loader.load()
    print(f"  -> {len(docs)} page(s)")
    return docs


def load_mp4_transcription(path: Path) -> list[Document]:
    """Transcribe MP4 (audio) with Whisper and return as one document."""
    print(f"  Transcribing audio/video: {path.name} (may take a while) ...")
    try:
        import whisper
    except ImportError:
        raise ImportError("openai-whisper is required for MP4 transcription. Install with: uv add openai-whisper")
    model = whisper.load_model("base")
    result = model.transcribe(str(path), fp16=False)
    text = result.get("text", "").strip()
    if not text:
        print(f"  -> 0 document(s) (no speech detected)")
        return []
    print(f"  -> 1 document ({len(text)} chars)")
    return [
        Document(
            page_content=text,
            metadata={"source": str(path), "type": "mp4_transcription", "title": path.name},
        )
    ]


def load_document(path: Path) -> list[Document]:
    """Load one file: PDF or MP4 (transcription)."""
    path = Path(path)
    if not path.exists():
        return []
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in (".mp4", ".m4a", ".webm", ".mp3", ".wav"):
        return load_mp4_transcription(path)
    return []


def ingest_directory(data_dir: Path | None = None) -> list[Document]:
    """Ingest all PDF and MP4 files from directory. Returns flat list of documents."""
    data_dir = data_dir or DATA_DIR
    data_dir = Path(data_dir)
    if not data_dir.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print("Ingestion: data directory created (empty). No files to load.")
        return []

    files = [
        p for p in data_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".pdf", ".mp4", ".m4a", ".webm", ".mp3", ".wav")
    ]
    print(f"Ingestion: found {len(files)} file(s) in {data_dir}")
    if not files:
        return []

    all_docs: list[Document] = []
    for i, path in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {path.name}")
        try:
            docs = load_document(path)
            for d in docs:
                if d.metadata.get("source") is None:
                    d.metadata["source"] = str(path)
            all_docs.extend(docs)
        except Exception as e:
            print(f"  -> failed: {e}")
    print(f"Ingestion complete: {len(all_docs)} document(s) from {len(files)} file(s).")
    return all_docs
