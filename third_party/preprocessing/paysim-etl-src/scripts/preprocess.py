from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from utils import (
    CSV_DTYPES,
    DEFAULT_BASE_TIMESTAMP,
    DEFAULT_CHUNKSIZE,
    DEFAULT_PERCENTILE,
    DEFAULT_RESERVOIR_SIZE,
    LARGE_FIXED_THRESHOLD,
    ProgressTracker,
    REQUIRED_COLUMNS,
    ReservoirSampler,
    append_rows_csv,
    build_paths,
    coerce_numeric_columns,
    detect_balance_anomaly,
    deterministic_hash,
    ensure_directories,
    estimated_runtime_message,
    format_seconds,
    infer_account_type,
    normalize_text,
    overwrite_csv,
    parse_base_timestamp,
    read_state,
    sequential_id,
    setup_logging,
    stable_partition,
    step_to_timestamp,
    write_state,
)

TRANSACTIONS_FIELDS = [
    "transaction_id",
    "source_account",
    "destination_account",
    "transaction_type",
    "amount",
    "transaction_time",
    "fraud_flag",
    "flagged_by_system",
]

LEDGER_FIELDS = [
    "ledger_id",
    "transaction_id",
    "account_no",
    "entry_type",
    "amount",
    "created_at",
]

BALANCE_HISTORY_FIELDS = [
    "balance_history_id",
    "transaction_id",
    "account_no",
    "balance_role",
    "before_balance",
    "after_balance",
    "timestamp",
]

ANOMALY_FIELDS = [
    "anomaly_id",
    "transaction_id",
    "account_no",
    "anomaly_type",
    "severity",
    "reason",
    "created_at",
]

AUDIT_FIELDS = [
    "audit_id",
    "job_id",
    "actor_user_id",
    "event_type",
    "entity_type",
    "entity_id",
    "event_timestamp",
    "details",
]

IMPORT_JOB_FIELDS = [
    "job_id",
    "source_file",
    "status",
    "started_at",
    "completed_at",
    "chunks_processed",
    "raw_rows_read",
    "valid_rows_written",
    "invalid_rows_skipped",
    "transactions_written",
    "ledger_rows_written",
    "balance_history_rows_written",
    "anomaly_rows_written",
    "large_tx_percentile_threshold",
    "notes",
]

ACCOUNTS_FIELDS = [
    "account_id",
    "account_no",
    "account_type",
    "status",
    "created_at",
]

NUMERIC_COLUMNS = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunked PaySim preprocessing pipeline")
    parser.add_argument(
        "--input",
        default="PS_20174392719_1491204439457_log.csv",
        help="Path to the raw PaySim CSV file",
    )
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root used to resolve output and log directories",
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for processed output directory")
    parser.add_argument("--log-dir", default=None, help="Optional override for logs directory")
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE, help="Rows per pandas chunk")
    parser.add_argument(
        "--large-tx-percentile",
        type=float,
        default=DEFAULT_PERCENTILE,
        help="Percentile used for large transaction anomaly detection",
    )
    parser.add_argument(
        "--reservoir-size",
        type=int,
        default=DEFAULT_RESERVOIR_SIZE,
        help="Reservoir sample size used to approximate the amount percentile",
    )
    parser.add_argument(
        "--base-timestamp",
        default=DEFAULT_BASE_TIMESTAMP,
        help="ISO timestamp used as the base for step(hour) conversion",
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=None,
        help="Optional row cap for quick testing without scanning the full dataset",
    )
    parser.add_argument(
        "--audit-sample-size",
        type=int,
        default=250,
        help="Upper bound for sampled transaction/balance audit events",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume by skipping completed phases recorded in the state manifest",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete prior processed outputs and restart all phases from scratch",
    )
    parser.add_argument(
        "--skip-synthetic",
        action="store_true",
        help="Skip synthetic RBAC generation at the end of preprocessing",
    )
    return parser.parse_args()


def iter_chunks(input_path: Path, chunksize: int) -> Any:
    return pd.read_csv(
        input_path,
        usecols=REQUIRED_COLUMNS,
        dtype=CSV_DTYPES,
        chunksize=chunksize,
        low_memory=True,
        on_bad_lines="skip",
    )


def validate_header(input_path: Path) -> None:
    with input_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
    missing = [column for column in REQUIRED_COLUMNS if column not in header]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def clear_previous_outputs(processed_dir: Path, logs_dir: Path) -> None:
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    if logs_dir.exists():
        state_file = logs_dir / "preprocess_state.json"
        if state_file.exists():
            state_file.unlink()


def sanitize_chunk(frame: pd.DataFrame, base_timestamp: datetime) -> tuple[pd.DataFrame, int]:
    cleaned = frame.copy()
    cleaned["type"] = normalize_text(cleaned["type"]).str.upper()
    cleaned["nameOrig"] = normalize_text(cleaned["nameOrig"])
    cleaned["nameDest"] = normalize_text(cleaned["nameDest"])
    cleaned = coerce_numeric_columns(cleaned, NUMERIC_COLUMNS)

    valid_mask = (
        cleaned["step"].notna()
        & cleaned["amount"].notna()
        & cleaned["type"].ne("")
        & cleaned["nameOrig"].ne("")
        & cleaned["nameDest"].ne("")
        & np.isfinite(cleaned["amount"])
    )

    invalid_rows = int((~valid_mask).sum())
    valid = cleaned.loc[valid_mask].copy()
    if valid.empty:
        return valid, invalid_rows

    valid["step"] = valid["step"].astype("int64")
    valid["transaction_time"] = step_to_timestamp(base_timestamp, valid["step"])
    valid["transaction_time"] = pd.to_datetime(valid["transaction_time"], utc=True)
    valid["isFraud"] = valid["isFraud"].fillna(0).astype("int8")
    valid["isFlaggedFraud"] = valid["isFlaggedFraud"].fillna(0).astype("int8")
    return valid, invalid_rows


def trim_to_sample(frame: pd.DataFrame, remaining_rows: int | None) -> tuple[pd.DataFrame, int | None]:
    if remaining_rows is None:
        return frame, None
    trimmed = frame.head(remaining_rows)
    remaining_after = remaining_rows - len(trimmed)
    return trimmed, max(remaining_after, 0)


def write_account_observations(valid_chunk: pd.DataFrame, temp_dir: Path) -> int:
    timestamps = valid_chunk["transaction_time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    origin_accounts = pd.DataFrame(
        {
            "account_no": valid_chunk["nameOrig"],
            "account_type": valid_chunk["nameOrig"].map(infer_account_type),
            "first_seen": timestamps,
        }
    )
    destination_accounts = pd.DataFrame(
        {
            "account_no": valid_chunk["nameDest"],
            "account_type": valid_chunk["nameDest"].map(infer_account_type),
            "first_seen": timestamps,
        }
    )
    accounts = pd.concat([origin_accounts, destination_accounts], ignore_index=True)
    accounts = accounts.loc[accounts["account_no"].ne("")].copy()
    if accounts.empty:
        return 0

    accounts["partition"] = accounts["account_no"].map(stable_partition)
    written = 0
    for partition_id, group in accounts.groupby("partition"):
        partition_path = temp_dir / f"accounts_part_{int(partition_id):03d}.csv"
        partition_rows = group[["account_no", "account_type", "first_seen"]].to_dict(orient="records")
        written += append_rows_csv(partition_path, partition_rows, ["account_no", "account_type", "first_seen"])
    return written


def finalize_accounts(temp_dir: Path, accounts_path: Path) -> int:
    if accounts_path.exists():
        accounts_path.unlink()

    total_accounts = 0
    for partition_path in sorted(temp_dir.glob("accounts_part_*.csv")):
        partition = pd.read_csv(partition_path, dtype={"account_no": "string", "account_type": "string", "first_seen": "string"})
        if partition.empty:
            continue
        partition["account_no"] = normalize_text(partition["account_no"])
        partition["account_type"] = normalize_text(partition["account_type"])
        partition["first_seen"] = normalize_text(partition["first_seen"])
        partition = partition.sort_values(["account_no", "first_seen"])
        aggregated = (
            partition.groupby("account_no", as_index=False)
            .agg(account_type=("account_type", "first"), created_at=("first_seen", "min"))
            .sort_values("account_no")
        )
        rows = []
        for record in aggregated.itertuples(index=False):
            account_type = record.account_type or infer_account_type(record.account_no)
            rows.append(
                {
                    "account_id": deterministic_hash(record.account_no, "ACC"),
                    "account_no": record.account_no,
                    "account_type": account_type,
                    "status": "ACTIVE",
                    "created_at": record.created_at,
                }
            )
        total_accounts += append_rows_csv(accounts_path, rows, ACCOUNTS_FIELDS)
    return total_accounts


def profile_and_extract_accounts(
    input_path: Path,
    processed_dir: Path,
    temp_dir: Path,
    state_path: Path,
    base_timestamp: datetime,
    args: argparse.Namespace,
    logger: Any,
) -> dict[str, Any]:
    state = read_state(state_path)
    if args.resume and state.get("phases", {}).get("profile", {}).get("status") == "completed":
        logger.info("Skipping profile phase because state manifest marks it as completed")
        return state["phases"]["profile"]

    temp_dir.mkdir(parents=True, exist_ok=True)
    for partition_file in temp_dir.glob("accounts_part_*.csv"):
        partition_file.unlink()

    tracker = ProgressTracker(started_at=time.time())
    sampler = ReservoirSampler(args.reservoir_size)
    profile_metrics: dict[str, Any] = {
        "status": "running",
        "chunks_processed": 0,
        "raw_rows_read": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "fraud_rows": 0,
        "flagged_rows": 0,
        "account_observation_rows": 0,
        "min_step": None,
        "max_step": None,
        "large_tx_percentile_threshold": LARGE_FIXED_THRESHOLD,
        "accounts_written": 0,
    }

    remaining_rows = args.sample_rows
    for chunk_index, chunk in enumerate(iter_chunks(input_path, args.chunksize), start=1):
        chunk, remaining_rows = trim_to_sample(chunk, remaining_rows)
        if chunk.empty:
            break

        tracker.chunks_processed += 1
        tracker.rows_processed += len(chunk)
        profile_metrics["raw_rows_read"] += len(chunk)

        valid_chunk, invalid_rows = sanitize_chunk(chunk, base_timestamp)
        profile_metrics["invalid_rows"] += invalid_rows
        profile_metrics["valid_rows"] += len(valid_chunk)
        if not valid_chunk.empty:
            sampler.update_many(valid_chunk["amount"].tolist())
            profile_metrics["fraud_rows"] += int(valid_chunk["isFraud"].sum())
            profile_metrics["flagged_rows"] += int(valid_chunk["isFlaggedFraud"].sum())
            current_min_step = int(valid_chunk["step"].min())
            current_max_step = int(valid_chunk["step"].max())
            profile_metrics["min_step"] = current_min_step if profile_metrics["min_step"] is None else min(profile_metrics["min_step"], current_min_step)
            profile_metrics["max_step"] = current_max_step if profile_metrics["max_step"] is None else max(profile_metrics["max_step"], current_max_step)
            profile_metrics["account_observation_rows"] += write_account_observations(valid_chunk, temp_dir)

        logger.info("Profile pass chunk %s | %s", chunk_index, estimated_runtime_message(tracker))
        if remaining_rows == 0:
            break

    profile_metrics["chunks_processed"] = tracker.chunks_processed
    profile_metrics["large_tx_percentile_threshold"] = max(
        LARGE_FIXED_THRESHOLD,
        sampler.percentile(args.large_tx_percentile),
    )
    profile_metrics["accounts_written"] = finalize_accounts(temp_dir, processed_dir / "accounts.csv")
    profile_metrics["status"] = "completed"

    state.setdefault("phases", {})["profile"] = profile_metrics
    write_state(state_path, state)
    logger.info(
        "Profile phase completed | valid_rows=%s | invalid_rows=%s | accounts=%s | percentile_threshold=%.2f",
        f"{profile_metrics['valid_rows']:,}",
        f"{profile_metrics['invalid_rows']:,}",
        f"{profile_metrics['accounts_written']:,}",
        profile_metrics["large_tx_percentile_threshold"],
    )
    return profile_metrics


def make_audit_row(job_id: str, event_type: str, entity_type: str, entity_id: str, details: str, timestamp: str, actor_user_id: str = "system") -> dict[str, Any]:
    payload = f"{job_id}|{event_type}|{entity_type}|{entity_id}|{timestamp}|{details}"
    return {
        "audit_id": deterministic_hash(payload, "AUD"),
        "job_id": job_id,
        "actor_user_id": actor_user_id,
        "event_type": event_type,
        "entity_type": entity_type,
        "entity_id": entity_id,
        "event_timestamp": timestamp,
        "details": details,
    }


def append_chunk_outputs(
    processed_dir: Path,
    transactions_rows: list[dict[str, Any]],
    ledger_rows: list[dict[str, Any]],
    balance_rows: list[dict[str, Any]],
    anomaly_rows: list[dict[str, Any]],
    audit_rows: list[dict[str, Any]],
) -> dict[str, int]:
    counts = {
        "transactions": append_rows_csv(processed_dir / "transactions.csv", transactions_rows, TRANSACTIONS_FIELDS),
        "ledger": append_rows_csv(processed_dir / "ledger.csv", ledger_rows, LEDGER_FIELDS),
        "balance_history": append_rows_csv(processed_dir / "balance_history.csv", balance_rows, BALANCE_HISTORY_FIELDS),
        "anomaly_flags": append_rows_csv(processed_dir / "anomaly_flags.csv", anomaly_rows, ANOMALY_FIELDS),
        "audit_logs": append_rows_csv(processed_dir / "audit_logs.csv", audit_rows, AUDIT_FIELDS),
    }
    return counts


def generate_fact_outputs(
    input_path: Path,
    processed_dir: Path,
    state_path: Path,
    base_timestamp: datetime,
    args: argparse.Namespace,
    profile_metrics: dict[str, Any],
    logger: Any,
) -> dict[str, Any]:
    state = read_state(state_path)
    if args.resume and state.get("phases", {}).get("facts", {}).get("status") == "completed":
        logger.info("Skipping fact generation phase because state manifest marks it as completed")
        return state["phases"]["facts"]

    threshold = float(profile_metrics["large_tx_percentile_threshold"])
    tracker = ProgressTracker(started_at=time.time())
    started_at = datetime.now(timezone.utc)
    started_at_text = started_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    job_id = f"JOB{started_at.strftime('%Y%m%d%H%M%S')}"

    facts_metrics: dict[str, Any] = {
        "status": "running",
        "job_id": job_id,
        "chunks_processed": 0,
        "raw_rows_read": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "transactions_written": 0,
        "ledger_rows_written": 0,
        "balance_history_rows_written": 0,
        "anomaly_rows_written": 0,
        "audit_rows_written": 0,
        "large_tx_percentile_threshold": threshold,
    }

    audit_rows = [
        make_audit_row(job_id, "IMPORT_STARTED", "IMPORT_JOB", job_id, "Chunked preprocessing started", started_at_text),
        make_audit_row(job_id, "PHASE_COMPLETED", "ACCOUNTS", "accounts.csv", "Accounts profiling completed", started_at_text),
    ]
    append_rows_csv(processed_dir / "audit_logs.csv", audit_rows, AUDIT_FIELDS)
    facts_metrics["audit_rows_written"] += len(audit_rows)

    transaction_index = 0
    ledger_index = 0
    balance_index = 0
    anomaly_index = 0
    sampled_audit_events = 0

    remaining_rows = args.sample_rows
    for chunk_index, chunk in enumerate(iter_chunks(input_path, args.chunksize), start=1):
        chunk, remaining_rows = trim_to_sample(chunk, remaining_rows)
        if chunk.empty:
            break

        tracker.chunks_processed += 1
        tracker.rows_processed += len(chunk)
        facts_metrics["raw_rows_read"] += len(chunk)

        valid_chunk, invalid_rows = sanitize_chunk(chunk, base_timestamp)
        facts_metrics["invalid_rows"] += invalid_rows
        facts_metrics["valid_rows"] += len(valid_chunk)

        transactions_rows: list[dict[str, Any]] = []
        ledger_rows: list[dict[str, Any]] = []
        balance_rows: list[dict[str, Any]] = []
        anomaly_rows: list[dict[str, Any]] = []
        chunk_audit_rows: list[dict[str, Any]] = []

        for row in valid_chunk.itertuples(index=False):
            transaction_index += 1
            transaction_id = sequential_id("TXN", transaction_index)
            transaction_time = pd.Timestamp(row.transaction_time).strftime("%Y-%m-%dT%H:%M:%SZ")
            amount = float(row.amount)
            source_account = str(row.nameOrig)
            destination_account = str(row.nameDest)
            transaction_type = str(row.type)
            fraud_flag = int(row.isFraud)
            flagged_by_system = int(row.isFlaggedFraud)

            transactions_rows.append(
                {
                    "transaction_id": transaction_id,
                    "source_account": source_account,
                    "destination_account": destination_account,
                    "transaction_type": transaction_type,
                    "amount": f"{amount:.2f}",
                    "transaction_time": transaction_time,
                    "fraud_flag": fraud_flag,
                    "flagged_by_system": flagged_by_system,
                }
            )

            for account_no, entry_type in ((source_account, "DEBIT"), (destination_account, "CREDIT")):
                ledger_index += 1
                ledger_rows.append(
                    {
                        "ledger_id": sequential_id("LED", ledger_index),
                        "transaction_id": transaction_id,
                        "account_no": account_no,
                        "entry_type": entry_type,
                        "amount": f"{amount:.2f}",
                        "created_at": transaction_time,
                    }
                )

            balance_pairs = [
                (source_account, "SOURCE", float(row.oldbalanceOrg), float(row.newbalanceOrig), "source"),
                (destination_account, "DESTINATION", float(row.oldbalanceDest), float(row.newbalanceDest), "destination"),
            ]
            for account_no, role, before_balance, after_balance, anomaly_side in balance_pairs:
                if not account_no:
                    continue
                balance_index += 1
                balance_rows.append(
                    {
                        "balance_history_id": sequential_id("BAL", balance_index),
                        "transaction_id": transaction_id,
                        "account_no": account_no,
                        "balance_role": role,
                        "before_balance": f"{before_balance:.2f}",
                        "after_balance": f"{after_balance:.2f}",
                        "timestamp": transaction_time,
                    }
                )
                if detect_balance_anomaly(transaction_type, amount, before_balance, after_balance, anomaly_side):
                    anomaly_index += 1
                    anomaly_rows.append(
                        {
                            "anomaly_id": sequential_id("ANM", anomaly_index),
                            "transaction_id": transaction_id,
                            "account_no": account_no,
                            "anomaly_type": f"BALANCE_MISMATCH_{role}",
                            "severity": "HIGH",
                            "reason": f"Observed {role.lower()} balance does not match expected movement for {transaction_type}",
                            "created_at": transaction_time,
                        }
                    )

            if fraud_flag == 1:
                anomaly_index += 1
                anomaly_rows.append(
                    {
                        "anomaly_id": sequential_id("ANM", anomaly_index),
                        "transaction_id": transaction_id,
                        "account_no": source_account,
                        "anomaly_type": "FRAUD_CONFIRMED",
                        "severity": "CRITICAL",
                        "reason": "Raw dataset fraud flag is set to 1",
                        "created_at": transaction_time,
                    }
                )

            if amount >= LARGE_FIXED_THRESHOLD:
                anomaly_index += 1
                anomaly_rows.append(
                    {
                        "anomaly_id": sequential_id("ANM", anomaly_index),
                        "transaction_id": transaction_id,
                        "account_no": source_account,
                        "anomaly_type": "LARGE_TRANSACTION_FIXED",
                        "severity": "HIGH",
                        "reason": f"Transaction amount >= fixed threshold {LARGE_FIXED_THRESHOLD:.2f}",
                        "created_at": transaction_time,
                    }
                )

            if amount >= threshold:
                anomaly_index += 1
                anomaly_rows.append(
                    {
                        "anomaly_id": sequential_id("ANM", anomaly_index),
                        "transaction_id": transaction_id,
                        "account_no": source_account,
                        "anomaly_type": "LARGE_TRANSACTION_PERCENTILE",
                        "severity": "MEDIUM",
                        "reason": f"Transaction amount >= approximate {args.large_tx_percentile:.2f}th percentile threshold {threshold:.2f}",
                        "created_at": transaction_time,
                    }
                )

            if flagged_by_system == 1:
                anomaly_index += 1
                anomaly_rows.append(
                    {
                        "anomaly_id": sequential_id("ANM", anomaly_index),
                        "transaction_id": transaction_id,
                        "account_no": source_account,
                        "anomaly_type": "SYSTEM_FLAGGED",
                        "severity": "HIGH",
                        "reason": "isFlaggedFraud is set to 1",
                        "created_at": transaction_time,
                    }
                )

            if sampled_audit_events < args.audit_sample_size:
                chunk_audit_rows.append(
                    make_audit_row(
                        job_id,
                        "TRANSACTION_CREATED",
                        "TRANSACTION",
                        transaction_id,
                        f"Synthetic audit sample for {transaction_type} transaction",
                        transaction_time,
                    )
                )
                chunk_audit_rows.append(
                    make_audit_row(
                        job_id,
                        "BALANCE_UPDATED",
                        "TRANSACTION",
                        transaction_id,
                        f"Sampled balance history update for source={source_account} destination={destination_account}",
                        transaction_time,
                    )
                )
                sampled_audit_events += 1

        counts = append_chunk_outputs(
            processed_dir,
            transactions_rows,
            ledger_rows,
            balance_rows,
            anomaly_rows,
            chunk_audit_rows,
        )
        facts_metrics["transactions_written"] += counts["transactions"]
        facts_metrics["ledger_rows_written"] += counts["ledger"]
        facts_metrics["balance_history_rows_written"] += counts["balance_history"]
        facts_metrics["anomaly_rows_written"] += counts["anomaly_flags"]
        facts_metrics["audit_rows_written"] += counts["audit_logs"]
        logger.info(
            "Fact pass chunk %s | %s | tx=%s | anomalies=%s",
            chunk_index,
            estimated_runtime_message(tracker, total_rows_hint=profile_metrics.get("raw_rows_read")),
            f"{facts_metrics['transactions_written']:,}",
            f"{facts_metrics['anomaly_rows_written']:,}",
        )

        if remaining_rows == 0:
            break

    completed_at = datetime.now(timezone.utc)
    completed_at_text = completed_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    closing_audit_rows = [
        make_audit_row(job_id, "IMPORT_COMPLETED", "IMPORT_JOB", job_id, "Chunked preprocessing finished", completed_at_text),
        make_audit_row(job_id, "PHASE_COMPLETED", "FACT_EXPORT", "processed", "Transaction and anomaly exports completed", completed_at_text),
    ]
    append_rows_csv(processed_dir / "audit_logs.csv", closing_audit_rows, AUDIT_FIELDS)
    facts_metrics["audit_rows_written"] += len(closing_audit_rows)

    import_job_row = {
        "job_id": job_id,
        "source_file": input_path.name,
        "status": "COMPLETED",
        "started_at": started_at_text,
        "completed_at": completed_at_text,
        "chunks_processed": facts_metrics["chunks_processed"] or tracker.chunks_processed,
        "raw_rows_read": facts_metrics["raw_rows_read"],
        "valid_rows_written": facts_metrics["valid_rows"],
        "invalid_rows_skipped": facts_metrics["invalid_rows"],
        "transactions_written": facts_metrics["transactions_written"],
        "ledger_rows_written": facts_metrics["ledger_rows_written"],
        "balance_history_rows_written": facts_metrics["balance_history_rows_written"],
        "anomaly_rows_written": facts_metrics["anomaly_rows_written"],
        "large_tx_percentile_threshold": f"{threshold:.2f}",
        "notes": f"Elapsed runtime {format_seconds((completed_at - started_at).total_seconds())}; sample_rows={args.sample_rows or 'FULL'}",
    }
    append_rows_csv(processed_dir / "import_jobs.csv", [import_job_row], IMPORT_JOB_FIELDS)

    facts_metrics["chunks_processed"] = tracker.chunks_processed
    facts_metrics["status"] = "completed"
    state.setdefault("phases", {})["facts"] = facts_metrics
    state["last_run"] = {
        "job_id": job_id,
        "completed_at": completed_at_text,
        "source_file": input_path.name,
    }
    write_state(state_path, state)
    logger.info(
        "Fact phase completed | tx=%s | ledger=%s | balance=%s | anomalies=%s | audit=%s",
        f"{facts_metrics['transactions_written']:,}",
        f"{facts_metrics['ledger_rows_written']:,}",
        f"{facts_metrics['balance_history_rows_written']:,}",
        f"{facts_metrics['anomaly_rows_written']:,}",
        f"{facts_metrics['audit_rows_written']:,}",
    )
    return facts_metrics


def maybe_generate_synthetic_assets(project_root: Path, processed_dir: Path, logger: Any) -> None:
    if not (CURRENT_DIR / "generate_synthetic.py").exists():
        logger.warning("Synthetic generator script not found yet; skipping synthetic asset generation")
        return
    from generate_synthetic import generate_synthetic_assets

    generate_synthetic_assets(project_root=project_root, processed_dir=processed_dir, logger=logger)


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    paths = build_paths(project_root=project_root, output_dir=output_dir, log_dir=log_dir)

    if args.overwrite:
        clear_previous_outputs(paths["processed_dir"], paths["logs_dir"])

    ensure_directories(paths)
    logger = setup_logging(paths["logs_dir"], logger_name="preprocess")

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = (project_root / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Raw CSV not found: {input_path}")

    validate_header(input_path)
    base_timestamp = parse_base_timestamp(args.base_timestamp)
    state_path = paths["logs_dir"] / "preprocess_state.json"

    logger.info("Starting PaySim preprocessing for %s", input_path)
    profile_metrics = profile_and_extract_accounts(
        input_path=input_path,
        processed_dir=paths["processed_dir"],
        temp_dir=paths["temp_dir"],
        state_path=state_path,
        base_timestamp=base_timestamp,
        args=args,
        logger=logger,
    )
    generate_fact_outputs(
        input_path=input_path,
        processed_dir=paths["processed_dir"],
        state_path=state_path,
        base_timestamp=base_timestamp,
        args=args,
        profile_metrics=profile_metrics,
        logger=logger,
    )

    if not args.skip_synthetic:
        maybe_generate_synthetic_assets(project_root=project_root, processed_dir=paths["processed_dir"], logger=logger)

    logger.info("Pipeline completed successfully")


if __name__ == "__main__":
    main()
