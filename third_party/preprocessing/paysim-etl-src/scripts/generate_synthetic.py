from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import bcrypt
from faker import Faker

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from utils import RANDOM_SEED, append_rows_csv, build_paths, deterministic_hash, ensure_directories, overwrite_csv, setup_logging

ROLES = [
    ("ROLE0001", "admin", "Administrative access to manage ETL operations and platform settings"),
    ("ROLE0002", "auditor", "Read access to audit trails, anomaly outputs, and compliance reports"),
    ("ROLE0003", "teller", "Operational access for transaction review and balance inquiries"),
    ("ROLE0004", "analyst", "Analytical access for fraud investigation and reporting"),
]

USERS_FIELDS = [
    "user_id",
    "username",
    "full_name",
    "email",
    "password_hash",
    "status",
    "created_at",
]

ROLES_FIELDS = ["role_id", "role_name", "description"]
USER_ROLES_FIELDS = ["user_role_id", "user_id", "role_id", "assigned_at"]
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic RBAC and audit artifacts")
    parser.add_argument(
        "--project-root",
        default=str(Path(__file__).resolve().parents[1]),
        help="Project root used to resolve data and logs directories",
    )
    parser.add_argument("--output-dir", default=None, help="Optional override for processed output directory")
    parser.add_argument("--log-dir", default=None, help="Optional override for logs directory")
    parser.add_argument("--user-count", type=int, default=32, help="Number of synthetic users to generate (20-50 recommended)")
    return parser.parse_args()


def hash_password(raw_password: str) -> str:
    hashed = bcrypt.hashpw(raw_password.encode("utf-8"), bcrypt.gensalt(rounds=12))
    return hashed.decode("utf-8")


def build_user_rows(user_count: int) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    if not 20 <= user_count <= 50:
        raise ValueError("user_count must be between 20 and 50 for this academic project")

    fake = Faker()
    Faker.seed(RANDOM_SEED)
    rng = random.Random(RANDOM_SEED)
    created_at_base = datetime(2024, 1, 2, tzinfo=timezone.utc)

    roles_rows = [
        {"role_id": role_id, "role_name": role_name, "description": description}
        for role_id, role_name, description in ROLES
    ]

    role_weights = [1, 4, 5, 6]
    users_rows: list[dict[str, str]] = []
    user_roles_rows: list[dict[str, str]] = []

    for index in range(1, user_count + 1):
        profile = fake.simple_profile()
        created_at = (created_at_base + timedelta(minutes=index * 13)).strftime("%Y-%m-%dT%H:%M:%SZ")
        username = f"{profile['username']}_{index:02d}".lower()
        user_id = f"USR{index:04d}"
        password_hash = hash_password(f"SecurePaySim!{index:02d}")
        users_rows.append(
            {
                "user_id": user_id,
                "username": username,
                "full_name": profile["name"],
                "email": profile["mail"].lower(),
                "password_hash": password_hash,
                "status": "ACTIVE",
                "created_at": created_at,
            }
        )

        assigned_count = 1 if rng.random() < 0.72 else 2
        selected_roles = rng.sample([role_id for role_id, _, _ in ROLES], counts=role_weights, k=assigned_count)
        for role_offset, role_id in enumerate(sorted(set(selected_roles)), start=1):
            user_roles_rows.append(
                {
                    "user_role_id": deterministic_hash(f"{user_id}|{role_id}", "URM"),
                    "user_id": user_id,
                    "role_id": role_id,
                    "assigned_at": (created_at_base + timedelta(minutes=index * 13 + role_offset)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )

    return users_rows, roles_rows, user_roles_rows


def build_audit_rows(users_rows: list[dict[str, str]], user_roles_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    audit_rows: list[dict[str, str]] = []
    audit_job_id = "JOB_SYNTHETIC_RBAC"
    for user in users_rows:
        audit_rows.append(
            {
                "audit_id": deterministic_hash(f"USER_CREATED|{user['user_id']}", "AUD"),
                "job_id": audit_job_id,
                "actor_user_id": "system",
                "event_type": "USER_CREATED",
                "entity_type": "USER",
                "entity_id": user["user_id"],
                "event_timestamp": user["created_at"],
                "details": f"Synthetic RBAC user provisioned for academic ETL demo: {user['username']}",
            }
        )
    for row in user_roles_rows:
        audit_rows.append(
            {
                "audit_id": deterministic_hash(f"ROLE_ASSIGNED|{row['user_role_id']}", "AUD"),
                "job_id": audit_job_id,
                "actor_user_id": row["user_id"],
                "event_type": "ROLE_ASSIGNED",
                "entity_type": "USER_ROLE",
                "entity_id": row["user_role_id"],
                "event_timestamp": row["assigned_at"],
                "details": f"Synthetic role assignment created for role {row['role_id']}",
            }
        )
    return audit_rows


def generate_synthetic_assets(project_root: Path, processed_dir: Path | None = None, logger: Any | None = None, user_count: int = 32) -> dict[str, int]:
    paths = build_paths(project_root=project_root, output_dir=processed_dir)
    ensure_directories(paths)
    logger = logger or setup_logging(paths["logs_dir"], logger_name="synthetic")

    users_rows, roles_rows, user_roles_rows = build_user_rows(user_count=user_count)
    audit_rows = build_audit_rows(users_rows, user_roles_rows)

    overwrite_csv(paths["processed_dir"] / "roles.csv", roles_rows, ROLES_FIELDS)
    overwrite_csv(paths["processed_dir"] / "users.csv", users_rows, USERS_FIELDS)
    overwrite_csv(paths["processed_dir"] / "user_roles.csv", user_roles_rows, USER_ROLES_FIELDS)
    audit_count = append_rows_csv(paths["processed_dir"] / "audit_logs.csv", audit_rows, AUDIT_FIELDS)

    logger.info(
        "Synthetic asset generation completed | users=%s | roles=%s | user_roles=%s | audit_rows=%s",
        f"{len(users_rows):,}",
        f"{len(roles_rows):,}",
        f"{len(user_roles_rows):,}",
        f"{audit_count:,}",
    )
    return {
        "users": len(users_rows),
        "roles": len(roles_rows),
        "user_roles": len(user_roles_rows),
        "audit_rows": audit_count,
    }


def main() -> None:
    args = parse_args()
    project_root = Path(args.project_root).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    log_dir = Path(args.log_dir).resolve() if args.log_dir else None
    paths = build_paths(project_root=project_root, output_dir=output_dir, log_dir=log_dir)
    ensure_directories(paths)
    logger = setup_logging(paths["logs_dir"], logger_name="synthetic")
    generate_synthetic_assets(project_root=project_root, processed_dir=paths["processed_dir"], logger=logger, user_count=args.user_count)


if __name__ == "__main__":
    main()
