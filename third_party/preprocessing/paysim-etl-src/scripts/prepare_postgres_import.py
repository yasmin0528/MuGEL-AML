from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from utils import build_paths, ensure_directories, setup_logging

IMPORT_ORDER = [
    "accounts",
    "roles",
    "users",
    "user_roles",
    "import_jobs",
    "transactions",
    "ledger",
    "balance_history",
    "anomaly_flags",
    "audit_logs",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PostgreSQL import artifacts for processed ETL outputs")
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root used to resolve sql, data, and logs directories",
    )
    parser.add_argument("--processed-dir", default=None, help="Optional override for processed output directory")
    parser.add_argument("--log-dir", default=None, help="Optional override for logs directory")
    parser.add_argument("--manifest-path", default=None, help="Optional override for the import manifest JSON path")
    return parser.parse_args()


def count_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def build_manifest(project_root: Path, processed_dir: Path) -> dict[str, Any]:
    sql_dir = project_root / "sql"
    tables = []
    for table_name in IMPORT_ORDER:
        csv_path = processed_dir / f"{table_name}.csv"
        container_csv_path = f"/tmp/paysim_import/{table_name}.csv"
        tables.append(
            {
                "table": table_name,
                "csv_path": str(csv_path),
                "row_count": count_rows(csv_path) if csv_path.exists() else None,
                "copy_sql": f"COPY secure_finance.{table_name} FROM '{container_csv_path}' WITH (FORMAT csv, HEADER true);",
            }
        )
    return {
        "schema_sql": str((sql_dir / "postgresql_schema.sql").resolve()),
        "indexes_sql": str((sql_dir / "postgresql_indexes.sql").resolve()),
        "advanced_indexes_sql": str((sql_dir / "postgresql_advanced_indexes.sql").resolve()),
        "security_sql": str((sql_dir / "postgresql_security.sql").resolve()),
        "fraud_detection_sql": str((sql_dir / "postgresql_fraud_detection.sql").resolve()),
        "partitioning_template_sql": str((sql_dir / "postgresql_partitioning_template.sql").resolve()),
        "copy_template_sql": str((sql_dir / "postgresql_copy_template.sql").resolve()),
        "import_order": IMPORT_ORDER,
        "tables": tables,
        "notes": [
            "Run schema first, then COPY in import_order, then build indexes.",
            "Optional advanced deployment SQL is available for composite indexes, security policies, fraud detection, and partitioning templates.",
            "This manifest assumes CSVs are staged inside the PostgreSQL container at /tmp/paysim_import.",
            "For large tables, disable synchronous_commit during bulk load if appropriate.",
            "Review the staging path inside postgresql_copy_template.sql before running psql.",
        ],
    }


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.processed_dir).resolve() if args.processed_dir else None
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    paths = build_paths(project_root=project_root, output_dir=output_dir, log_dir=log_dir)
    ensure_directories(paths)
    logger = setup_logging(paths["logs_dir"], logger_name="prepare_postgres_import")

    manifest_path = Path(args.manifest_path).resolve() if args.manifest_path else project_root / "sql" / "import_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(project_root=project_root, processed_dir=paths["processed_dir"])
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("PostgreSQL import manifest generated at %s", manifest_path)


if __name__ == "__main__":
    main()
