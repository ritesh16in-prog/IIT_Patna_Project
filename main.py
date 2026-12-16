import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent
load_dotenv(ROOT_DIR / ".env")

from complaint_processor.document_loader import discover_documents, extract_text
from complaint_processor.models import ProcessingResult
from complaint_processor.outputs import OutputWriter
from complaint_processor.transformers_client import TransformersClient
from complaint_processor.workflow import ComplaintWorkflow


def _project_path(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT_DIR / path


DATA_DIR = _project_path(os.getenv("DATA_DIR", "data"))
OUTPUT_DIR = _project_path(os.getenv("OUTPUT_DIR", "output"))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        paths = discover_documents(DATA_DIR)
    except FileNotFoundError as exc:
        logging.error("%s", exc)
        return 1
    if not paths:
        logging.warning("No .txt, .pdf, or .docx files found in %s", DATA_DIR)

    for path in sorted(DATA_DIR.iterdir(), key=lambda item: item.name.lower()):
        if path.is_file() and path not in paths:
            logging.warning("Skipping %s: unsupported or temporary file", path.name)

    writer = OutputWriter(OUTPUT_DIR)
    batch_size = max(1, int(os.getenv("BATCH_SIZE", "3")))
    workers = max(1, min(int(os.getenv("MAX_WORKERS", "3")), batch_size))
    threads_per_worker = max(1, (os.cpu_count() or 1) // (workers * 2))
    workflow = ComplaintWorkflow(TransformersClient(torch_threads=threads_per_worker))

    completed = writer.load_completed([path.name for path in paths])
    pending = [path for path in paths if path.name not in completed]
    logging.info(
        "%d documents found: %d already completed, %d to process in batches of %d",
        len(paths),
        len(completed),
        len(pending),
        batch_size,
    )
    results = {name: result for name, result in completed.items()}

    def process_document(path):
        logging.info("Processing %s", path.name)
        try:
            text = extract_text(path)
            case, email, summary = workflow.process(text)
            result = ProcessingResult(
                source_file=path.name,
                status="success",
                case=case,
                customer_email=email,
                case_summary=summary,
            )
            writer.write_success(result)
            logging.info("Completed %s", path.name)
        except Exception as exc:
            message = str(exc) or type(exc).__name__
            result = ProcessingResult(source_file=path.name, status="failed", error=message)
            logging.error("Failed to process %s: %s", path.name, message)
        return result

    def save_report():
        ordered = [results[path.name] for path in paths if path.name in results]
        return writer.write_report(ordered)

    save_report()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for start in range(0, len(pending), batch_size):
            batch = pending[start : start + batch_size]
            futures = [executor.submit(process_document, path) for path in batch]
            for batch_completed, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                results[result.source_file] = result
                processed_count = len(completed) + start + batch_completed
                batch_percent = batch_completed / len(batch) * 100
                overall_percent = processed_count / len(paths) * 100
                logging.info(
                    "Batch %d progress: %d/%d documents (%.1f%%); overall %d/%d (%.1f%%)",
                    start // batch_size + 1,
                    batch_completed,
                    len(batch),
                    batch_percent,
                    processed_count,
                    len(paths),
                    overall_percent,
                )
            report_path = save_report()
            logging.info(
                "Batch %d done (%d/%d pending). Report updated: %s",
                start // batch_size + 1,
                min(start + len(batch), len(pending)),
                len(pending),
                report_path,
            )

    report_path = save_report()
    all_results = list(results.values())
    logging.info(
        "Finished: %d succeeded, %d failed. Report: %s",
        sum(result.status == "success" for result in all_results),
        sum(result.status == "failed" for result in all_results),
        report_path,
    )
    return 1 if any(result.status == "failed" for result in all_results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
