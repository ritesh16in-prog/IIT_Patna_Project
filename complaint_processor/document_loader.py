from pathlib import Path


SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
TEXT_ENCODINGS = ("utf-8-sig", "cp1252")


def discover_documents(data_dir: Path):
    """Return supported documents in data_dir, skipping hidden files and Word lock files."""
    if not data_dir.is_dir():
        raise FileNotFoundError("Data folder does not exist: {}".format(data_dir))
    return sorted(
        (
            path
            for path in data_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
            and not path.name.startswith(("~$", "."))
        ),
        key=lambda path: path.name.lower(),
    )


def _read_text_file(path: Path) -> str:
    for encoding in TEXT_ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("Text file is not valid UTF-8 or Windows-1252 encoded")


def extract_text(path: Path) -> str:
    """Extract text from a supported document, raising ValueError for unreadable content."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".txt":
            text = _read_text_file(path)
        elif suffix == ".pdf":
            from pypdf import PdfReader

            pages = PdfReader(str(path)).pages
            text = "\n".join(page.extract_text() or "" for page in pages)
        elif suffix == ".docx":
            from docx import Document

            document = Document(str(path))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            tables = [
                " | ".join(cell.text for cell in row.cells)
                for table in document.tables
                for row in table.rows
            ]
            text = "\n".join(paragraphs + tables)
        else:
            raise ValueError("Unsupported document format: {}".format(suffix or "(no extension)"))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not read {} file: {}".format(suffix[1:].upper(), exc or type(exc).__name__)) from exc

    if not text.strip():
        raise ValueError("The document contains no extractable text")
    return text
