# Secure Financial Transaction Database

## Overview

This project implements a memory-efficient preprocessing and ETL pipeline for the PaySim financial transaction dataset. The pipeline is designed for academic database systems work where the raw dataset contains more than 6 million CSV rows and cannot be loaded into memory in a single pandas DataFrame on a 20 GB RAM machine.

The current scope stops at the preprocessing and normalized CSV generation stage. The generated files are intended to be imported into PostgreSQL in a later phase.

Raw dataset reference:

- PaySim dataset: https://www.kaggle.com/datasets/ealaxi/paysim1

## Project Goals

- Stream the raw PaySim CSV in chunks instead of loading the full file at once.
- Normalize the dataset into relational CSV outputs suitable for later PostgreSQL import.
- Generate double-entry ledger rows for each transaction.
- Preserve balance history snapshots for source and destination accounts.
- Detect fraud and anomaly conditions during preprocessing.
- Generate realistic synthetic RBAC and audit metadata for the academic system design.
- Keep the implementation resumable, observable, and appropriate for large-file processing.

## Project Structure

```text
project/
|
+-- data/
|   +-- raw/
|   +-- processed/
|
+-- logs/
|
+-- scripts/
|   +-- generate_synthetic.py
|   +-- prepare_postgres_import.py
|   +-- preprocess.py
|   +-- run_postgres_import.py
|   +-- utils.py
|   +-- validate_outputs.py
|
+-- sql/
|   +-- postgresql_copy_template.sql
|   +-- postgresql_indexes.sql
|   +-- postgresql_schema.sql
|
+-- requirements.txt
+-- README.md
```

Notes:

- The repository currently includes the raw CSV at the project root for convenience.
- The scripts resolve paths with pathlib and will create `data/raw`, `data/processed`, and `logs` automatically.
- Processed outputs are written incrementally into `data/processed`.

## Source Dataset

The PaySim CSV contains transaction simulation fields similar to:

- `step`
- `type`
- `amount`
- `nameOrig`
- `oldbalanceOrg`
- `newbalanceOrig`
- `nameDest`
- `oldbalanceDest`
- `newbalanceDest`
- `isFraud`
- `isFlaggedFraud`

The pipeline expects these columns to exist in the input file header.

## Preprocessing Architecture

The pipeline uses a two-pass chunked architecture.

### Pass 1: Profiling and Account Extraction

The first pass scans the CSV in pandas chunks and performs these tasks:

- validates required columns
- coerces numeric columns safely
- skips malformed or incomplete rows at the row level
- collects dataset metrics such as row counts and step range
- builds a bounded reservoir sample of transaction amounts
- estimates an approximate global large-transaction percentile threshold
- extracts account observations from `nameOrig` and `nameDest`
- writes temporary partitioned account files to avoid large in-memory deduplication
- finalizes `accounts.csv` by deduplicating accounts partition-by-partition

This pass allows anomaly rules to use a dataset-wide percentile threshold without sorting all amounts in memory.

### Pass 2: Fact Generation

The second pass streams the CSV again and incrementally writes:

- `transactions.csv`
- `ledger.csv`
- `balance_history.csv`
- `anomaly_flags.csv`
- `audit_logs.csv`
- `import_jobs.csv`

Each valid raw transaction becomes one normalized transaction row, two ledger rows, two balance snapshot rows, and zero or more anomaly rows.

### Synthetic Metadata Generation

The synthetic generator creates:

- `roles.csv`
- `users.csv`
- `user_roles.csv`

It also appends additional synthetic audit events to `audit_logs.csv`.

## ETL Flow

1. Read raw CSV header and validate required columns.
2. Stream the file in chunks using pandas `read_csv(..., chunksize=...)`.
3. Normalize strings and coerce numerics safely.
4. Skip invalid rows and log progress continuously.
5. Convert PaySim `step` into timestamps using a fixed base datetime plus step hours.
6. Extract account observations and write them into temporary hash partitions.
7. Finalize deduplicated accounts from partition files.
8. Re-stream the CSV and generate normalized transaction facts.
9. Generate double-entry ledger rows.
10. Generate source and destination balance history snapshots.
11. Emit anomaly records for fraud, large transactions, and suspicious balance inconsistencies.
12. Write import job metadata and audit events.
13. Generate synthetic RBAC data and append synthetic audit activity.

## Generated Datasets

### 1. `accounts.csv`

Fields:

- `account_id`
- `account_no`
- `account_type`
- `status`
- `created_at`

Rules:

- Extract unique accounts from both `nameOrig` and `nameDest`.
- `account_id` is deterministic from the account number.
- `account_type` is inferred from prefixes such as `C` for customer and `M` for merchant.
- `created_at` is the first observed transaction timestamp for that account.

### 2. `transactions.csv`

Fields:

- `transaction_id`
- `source_account`
- `destination_account`
- `transaction_type`
- `amount`
- `transaction_time`
- `fraud_flag`
- `flagged_by_system`

Rules:

- One valid input row becomes one transaction row.
- `transaction_id` is sequential in streaming order.
- `transaction_time` is derived from `base_timestamp + step(hours)`.

### 3. `ledger.csv`

Fields:

- `ledger_id`
- `transaction_id`
- `account_no`
- `entry_type`
- `amount`
- `created_at`

Rules:

- Every transaction emits exactly two rows.
- Source account gets a `DEBIT` entry.
- Destination account gets a `CREDIT` entry.

### 4. `balance_history.csv`

Fields:

- `balance_history_id`
- `transaction_id`
- `account_no`
- `balance_role`
- `before_balance`
- `after_balance`
- `timestamp`

Rules:

- Stores both source and destination balance snapshots.
- `balance_role` preserves whether the row describes the source or destination side.

### 5. `anomaly_flags.csv`

Fields:

- `anomaly_id`
- `transaction_id`
- `account_no`
- `anomaly_type`
- `severity`
- `reason`
- `created_at`

Rules:

- Emits one row per anomaly condition.
- A transaction can create multiple anomaly rows.

Current anomaly families:

- `FRAUD_CONFIRMED`
- `SYSTEM_FLAGGED`
- `LARGE_TRANSACTION_FIXED`
- `LARGE_TRANSACTION_PERCENTILE`
- `BALANCE_MISMATCH_SOURCE`
- `BALANCE_MISMATCH_DESTINATION`

### 6. `users.csv`

Fields:

- `user_id`
- `username`
- `full_name`
- `email`
- `password_hash`
- `status`
- `created_at`

Rules:

- Generates 20 to 50 synthetic users.
- Passwords are stored as bcrypt hashes.

### 7. `roles.csv`

Contains the fixed RBAC role catalog:

- `admin`
- `auditor`
- `teller`
- `analyst`

### 8. `user_roles.csv`

Maps synthetic users to one or two roles.

### 9. `audit_logs.csv`

Captures:

- import lifecycle events
- phase completion events
- sampled transaction and balance events
- synthetic user creation events
- synthetic role assignment events

Audit volume is intentionally bounded to avoid duplicating the fact layer for all 6+ million transactions.

### 10. `import_jobs.csv`

Stores run metadata including:

- job id
- source file
- status
- start/end times
- rows processed
- invalid rows skipped
- output counts
- derived percentile threshold

## Memory Optimization Strategy

The implementation is specifically designed for a machine with approximately 20 GB RAM.

Main strategies:

- pandas chunk processing via `chunksize`
- no full-file DataFrame concatenation
- incremental CSV writing with append mode
- bounded reservoir sampling instead of global sorting for percentile estimation
- partitioned temporary account extraction instead of keeping a full account map in memory
- phase-level resumability to avoid restarting successful work
- explicit dtype selection for CSV reads

This design keeps memory consumption bounded primarily by chunk size and temporary per-chunk working sets.

## Chunk Processing Strategy

Default chunk size:

- `200000` rows per chunk

Why this is reasonable:

- large enough to reduce Python overhead
- small enough to remain practical on a 20 GB machine
- tunable from the command line if a smaller memory envelope is needed

Example tuning:

- lower chunk size if the system starts swapping
- increase chunk size if I/O is fast and memory headroom remains comfortable

## Timestamp Generation

The PaySim dataset stores event order using the integer `step` column. In this project, `step` is treated as hours since a fixed base datetime.

Default base timestamp:

- `2024-01-01T00:00:00+00:00`

Formula:

- `transaction_time = base_timestamp + timedelta(hours=step)`

This creates realistic, monotonic event timestamps suitable for later database import and time-based analysis.

## Synthetic Data Generation

Synthetic security metadata is generated with:

- `Faker` for names and emails
- `bcrypt` for password hashing
- a fixed random seed for reproducibility

Design decisions:

- synthetic users are for RBAC and audit only
- users are not mapped to PaySim financial accounts
- role assignments are deterministic enough for repeatable demos but still realistic

## Resumability Strategy

The preprocessing script writes a manifest file to `logs/preprocess_state.json`.

Current resumability model:

- completed phases are recorded in the state file
- `--resume` skips phases that are already marked as completed
- `--overwrite` deletes prior processed outputs and restarts the pipeline

The current implementation is phase-resumable rather than row-offset resumable. This keeps the design robust without requiring complex chunk offset bookkeeping.

## Data Quality Validation Strategy

The project now includes a dedicated post-ETL validation script:

- `scripts/validate_outputs.py`

This validator is designed to stay memory-aware for large outputs. It performs:

- required file existence checks
- header validation for all generated CSV files
- row-count validation for each exported dataset
- import job consistency checks against generated CSV row counts
- invariant checks such as `ledger = 2 x transactions`
- bounded account reference integrity checks using a local SQLite scratch database instead of keeping all keys in memory

Validation output is written to:

- `data/processed/dq_report.json`

The validator exits with a non-zero status if any rule fails.

## PostgreSQL Import Preparation

The repository now includes PostgreSQL preparation artifacts, but it still does not execute database imports automatically.

Included files:

- `sql/postgresql_schema.sql`
- `sql/postgresql_indexes.sql`
- `sql/postgresql_copy_template.sql`
- `scripts/prepare_postgres_import.py`
- `scripts/run_postgres_import.py`

Purpose of each artifact:

- `postgresql_schema.sql` creates the normalized relational tables
- `postgresql_indexes.sql` adds recommended indexes after bulk load
- `postgresql_copy_template.sql` provides a `psql`-compatible bulk `\copy` template
- `prepare_postgres_import.py` generates an import manifest with table order, row counts, and COPY command stubs
- `run_postgres_import.py` stages CSVs into the Docker container, bulk-loads them, reconciles PostgreSQL row counts, and builds indexes

Recommended PostgreSQL load order:

- `accounts`
- `roles`
- `users`
- `user_roles`
- `import_jobs`
- `transactions`
- `ledger`
- `balance_history`
- `anomaly_flags`
- `audit_logs`

## Assumptions

- account creation timestamps are not present in the source data, so `created_at` is derived from the first observed transaction time
- `nameOrig` and `nameDest` are treated as account numbers for normalization
- account type can be reasonably inferred from the account identifier prefix
- percentile-based large transaction detection is approximate because it uses bounded reservoir sampling
- balance consistency rules are heuristic and based on transaction-type-specific expected movements

## Limitations

- parser-skipped malformed rows handled directly by the CSV reader are not counted separately from row-level invalid rows
- percentile-based anomaly thresholds are approximate, not exact full-dataset quantiles
- balance anomaly rules are heuristic and may not perfectly encode every PaySim transaction semantic edge case
- audit logs are sampled for transaction-level events to control file size
- the current scope prepares PostgreSQL import artifacts but does not connect to PostgreSQL or execute the load

## Runtime Expectations

Expected runtime depends on:

- storage speed
- Python environment performance
- chosen chunk size
- whether the pipeline runs on the full dataset or a sample

On a typical local machine, a full two-pass run over 6+ million rows will usually take several minutes to tens of minutes. The scripts log chunk throughput and elapsed time so you can observe real runtime on your machine.

## How to Run

### 1. Create and activate a Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run the full preprocessing pipeline

```powershell
python .\scripts\preprocess.py --input .\PS_20174392719_1491204439457_log.csv --overwrite
```

This command:

- profiles the dataset
- generates normalized CSV outputs
- creates import job metadata
- generates synthetic RBAC data unless `--skip-synthetic` is used

### 3. Run a smaller verification sample

```powershell
python .\scripts\preprocess.py --input .\PS_20174392719_1491204439457_log.csv --sample-rows 50000 --overwrite
```

### 4. Resume a previously completed phase set

```powershell
python .\scripts\preprocess.py --input .\PS_20174392719_1491204439457_log.csv --resume
```

### 5. Regenerate only synthetic RBAC metadata

```powershell
python .\scripts\generate_synthetic.py --user-count 32
```

### 6. Run post-ETL data quality validation

```powershell
python .\scripts\validate_outputs.py
```

### 7. Generate PostgreSQL import manifest

```powershell
python .\scripts\prepare_postgres_import.py
```

This command generates `sql/import_manifest.json` with:

- the recommended PostgreSQL load order
- row counts for each processed CSV
- file paths for schema and index scripts
- `\copy` command stubs for each table

### 8. Run the PostgreSQL import end-to-end

```powershell
python .\scripts\run_postgres_import.py
```

This command:

- stages `data/processed` into the running PostgreSQL Docker container
- applies `sql/postgresql_schema.sql`
- bulk-loads all CSVs in manifest order
- reconciles PostgreSQL row counts against `sql/import_manifest.json`
- writes the reconcile report to `logs/postgres_import_reconcile.json`
- applies `sql/postgresql_indexes.sql`

## Expected Output Files

After a successful run, `data/processed` should contain:

- `accounts.csv`
- `transactions.csv`
- `ledger.csv`
- `balance_history.csv`
- `anomaly_flags.csv`
- `users.csv`
- `roles.csv`
- `user_roles.csv`
- `audit_logs.csv`
- `import_jobs.csv`

Temporary account partition files are stored under `data/processed/temp` during preprocessing.

## Verification Recommendations

Recommended checks after a run:

- `ledger.csv` row count should be exactly twice `transactions.csv`
- all account references in transactions, ledger, and balance history should exist in `accounts.csv`
- all `isFraud = 1` rows should have matching anomaly rows
- timestamps should match the configured base timestamp plus `step` hours
- `roles.csv` should contain exactly four roles
- `users.csv` should contain between 20 and 50 users
- `python .\scripts\validate_outputs.py` should finish without reporting issues

## Future PostgreSQL Integration Plan

The next project phase can build directly on the prepared SQL/import artifacts and add:

- indexes and partitioning strategy
- constraints and foreign keys
- staging tables for raw ingestion
- dbt or SQL-based post-load validation
- role-based database permissions and row-level security where needed

This repository is still centered on preprocessing and CSV export, but it now also includes the preparation layer needed to start the PostgreSQL import phase cleanly.