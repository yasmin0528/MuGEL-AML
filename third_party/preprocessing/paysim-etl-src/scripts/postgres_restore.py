from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restore logical PostgreSQL backups or generate PITR recovery settings")
    subparsers = parser.add_subparsers(dest="command", required=True)

    logical = subparsers.add_parser("logical", help="Restore a .dump file into a target database")
    logical.add_argument("--container-name", default="secure_financial_db")
    logical.add_argument("--db-user", default="postgres")
    logical.add_argument("--target-db", required=True)
    logical.add_argument("--backup-path", required=True, help="Path inside the container, e.g. /backups/logical/file.dump")
    logical.add_argument("--drop-db", action="store_true", help="Drop and recreate the target database before restore")

    pitr = subparsers.add_parser("pitr-config", help="Write a recovery config snippet for PITR")
    pitr.add_argument("--output-path", required=True, help="Host path for the generated recovery settings file")
    pitr.add_argument("--wal-restore-dir", default="/backups/wal", help="WAL archive directory inside the recovery environment")
    pitr.add_argument("--target-time", required=True, help="Recovery target timestamp in ISO-8601 format")
    return parser.parse_args()


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True)


def logical_restore(args: argparse.Namespace) -> None:
    if args.drop_db:
        run_command([
            "docker",
            "exec",
            args.container_name,
            "psql",
            "-U",
            args.db_user,
            "-d",
            "postgres",
            "-c",
            f"DROP DATABASE IF EXISTS {args.target_db};",
        ])
        run_command([
            "docker",
            "exec",
            args.container_name,
            "psql",
            "-U",
            args.db_user,
            "-d",
            "postgres",
            "-c",
            f"CREATE DATABASE {args.target_db};",
        ])

    run_command([
        "docker",
        "exec",
        args.container_name,
        "pg_restore",
        "-U",
        args.db_user,
        "-d",
        args.target_db,
        "--clean",
        "--if-exists",
        args.backup_path,
    ])


def write_pitr_config(args: argparse.Namespace) -> None:
    output_path = Path(args.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        "\n".join(
            [
                "restore_command = 'cp {}/%f %p'".format(args.wal_restore_dir.rstrip("/")),
                "recovery_target_time = '{}'".format(args.target_time),
                "recovery_target_action = 'promote'",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    if args.command == "logical":
        logical_restore(args)
        return
    write_pitr_config(args)


if __name__ == "__main__":
    main()
