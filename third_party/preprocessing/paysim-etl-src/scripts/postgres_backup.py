from __future__ import annotations

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create logical or base PostgreSQL backups through the Docker container")
    parser.add_argument("--container-name", default="secure_financial_db", help="Running PostgreSQL container name")
    parser.add_argument("--db-name", default="secure_financial_db", help="Database name")
    parser.add_argument("--db-user", default="postgres", help="Database user")
    parser.add_argument("--backup-dir", default="/backups", help="Backup directory inside the container")
    parser.add_argument("--mode", choices=["logical", "base"], default="logical", help="Backup mode")
    parser.add_argument("--label", default=None, help="Optional backup label")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True)


def ensure_container_directory(container_name: str, backup_dir: str) -> None:
    run_command(["docker", "exec", container_name, "sh", "-lc", f"mkdir -p {backup_dir} {backup_dir}/logical {backup_dir}/base {backup_dir}/wal"])


def main() -> None:
    args = parse_args()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    label = args.label or timestamp
    ensure_container_directory(args.container_name, args.backup_dir)

    if args.mode == "logical":
        target = f"{args.backup_dir}/logical/{args.db_name}_{label}.dump"
        run_command([
            "docker",
            "exec",
            args.container_name,
            "pg_dump",
            "-U",
            args.db_user,
            "-d",
            args.db_name,
            "-Fc",
            "-f",
            target,
        ])
        print(target)
        return

    target = f"{args.backup_dir}/base/{args.db_name}_{label}"
    run_command([
        "docker",
        "exec",
        args.container_name,
        "pg_basebackup",
        "-U",
        args.db_user,
        "-D",
        target,
        "-Ft",
        "-z",
        "-X",
        "stream",
        "-c",
        "fast",
        "-l",
        f"base_{label}",
    ])
    print(target)


if __name__ == "__main__":
    main()
