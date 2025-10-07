"""
Utility script to retry failed document ingestions using the processing log.

Examples:
    python utils/reprocess_failed.py
    python utils/reprocess_failed.py --reason "Unsupported file format"
    python utils/reprocess_failed.py --limit 50
"""

import argparse
import json
import logging
import os
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Iterable, Tuple

from run_processing import EnhancedDocumentProcessor
from rag.vector_store import EnhancedVectorStoreManager

logger = logging.getLogger(__name__)


def parse_failures(log_path: str, reason_filter: str | None = None) -> OrderedDict[str, str]:
    """Extract failed file paths and reasons from the processing log."""
    failures: "OrderedDict[str, str]" = OrderedDict()

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")

    with open(log_path, "r", encoding="utf-8") as log_file:
        for line in log_file:
            if "Error processing " not in line:
                continue

            _, rest = line.split("Error processing ", 1)
            try:
                file_path, reason = rest.split(": ", 1)
            except ValueError:
                continue

            file_path = file_path.strip()
            reason = reason.strip()

            if reason_filter and reason_filter.lower() not in reason.lower():
                continue

            # De-duplicate while preserving order of first appearance
            failures.setdefault(file_path, reason)

    return failures


def process_files(
    file_paths: Iterable[str],
    vector_store: EnhancedVectorStoreManager | None = None,
) -> Tuple[int, Dict[str, str]]:
    """Process individual files and optionally append to the vector store."""
    processor = EnhancedDocumentProcessor()
    processor.processing_stats["start_time"] = datetime.now()

    still_failing: Dict[str, str] = {}

    for path in file_paths:
        processor.processing_stats["total_files"] += 1
        logger.info("Retrying: %s", path)

        result = processor.process_file(path)
        if result.success:
            processor.processed_chunks.extend(result.chunks)
            processor.processing_stats["successful_files"] += 1
            processor.processing_stats["total_chunks"] += len(result.chunks)
        else:
            logger.error("Retry failed for %s: %s", path, result.error_message)
            processor.processing_stats["failed_files"] += 1
            still_failing[path] = result.error_message or "Unknown error"

    processor.processing_stats["end_time"] = datetime.now()

    if processor.processed_chunks:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("data", "processed", f"chunks_retry_{timestamp}.jsonl")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as chunk_file:
            for chunk in processor.processed_chunks:
                chunk_dict = {
                    "content": chunk.content,
                    "metadata": chunk.metadata.model_dump(),
                }
                chunk_file.write(json.dumps(chunk_dict, ensure_ascii=False) + "\n")

        logger.info("Saved %s retried chunks to %s", len(processor.processed_chunks), output_path)

        if vector_store:
            logger.info("Appending retried chunks to vector store...")
            vector_store.add_chunks([{"content": c.content, "metadata": c.metadata.model_dump()} for c in processor.processed_chunks])

    return len(processor.processed_chunks), still_failing


def main() -> None:
    parser = argparse.ArgumentParser(description="Retry failed document ingestions.")
    parser.add_argument(
        "--log",
        default=os.path.join("data", "logs", "processing.log"),
        help="Path to processing log file (default: data/logs/processing.log)",
    )
    parser.add_argument(
        "--reason",
        help="Only retry failures whose reason contains this text (case-insensitive)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Maximum number of files to retry",
    )
    parser.add_argument(
        "--no-vector-store",
        action="store_true",
        help="Skip appending successful retries to the vector store",
    )

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    failures = parse_failures(args.log, args.reason)
    if not failures:
        logger.info("No matching failures found in %s", args.log)
        return

    paths = list(failures.keys())
    if args.limit:
        paths = paths[: args.limit]

    logger.info("Retrying %s failed files", len(paths))
    vector_store = None if args.no_vector_store else EnhancedVectorStoreManager()
    processed_count, still_failed = process_files(paths, vector_store=vector_store)

    logger.info("Successfully retried %s files", processed_count)
    if still_failed:
        logger.warning("The following files still failed:")
        for path, reason in still_failed.items():
            logger.warning(" - %s: %s", path, reason)


if __name__ == "__main__":
    main()
