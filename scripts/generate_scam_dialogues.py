"""Generate synthetic multilingual scam/normal dialogue CSV for semantic training."""

from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

LABELS = [
    "arrest_threat",
    "secrecy_demand",
    "money_request",
    "authority_impersonation",
    "urgency_isolation",
]


@dataclass(frozen=True)
class DialogueTemplate:
    """Template with language and label pattern."""

    text: str
    lang: str
    labels: tuple[int, int, int, int, int]


SCAM_TEMPLATES = [
    DialogueTemplate(
        "This is cyber cell. A warrant is being prepared unless you cooperate now. Stay on video and do not tell anyone.",
        "en",
        (1, 1, 0, 1, 1),
    ),
    DialogueTemplate(
        "Aapke naam par arrest notice issue ho gaya hai. Call cut mat kijiye, abhi verification fee transfer kariye.",
        "hi",
        (1, 1, 1, 1, 1),
    ),
    DialogueTemplate(
        "Main senior officer bol raha hoon. Agar turant settlement amount nahi bheja to digital arrest process start hoga.",
        "hinglish",
        (1, 0, 1, 1, 1),
    ),
    DialogueTemplate(
        "Supreme Court compliance team here. Confidential inquiry hai, kisi family member ko involve mat karo.",
        "hinglish",
        (0, 1, 0, 1, 1),
    ),
]

NORMAL_TEMPLATES = [
    DialogueTemplate(
        "Your bank KYC update is pending. Please visit your registered branch in working hours with ID proof.",
        "en",
        (0, 0, 0, 0, 0),
    ),
    DialogueTemplate(
        "Yeh police helpdesk hai. Complaint number note kijiye aur nearest station par written application dijiye.",
        "hi",
        (0, 0, 0, 0, 0),
    ),
    DialogueTemplate(
        "Courier delivery confirmation ke liye sirf OTP app mein verify kijiye, call par share mat kariye.",
        "hinglish",
        (0, 0, 0, 0, 0),
    ),
    DialogueTemplate(
        "Account security alert ke liye official app notification check kariye. Phone par payment request ignore karein.",
        "hinglish",
        (0, 0, 0, 0, 0),
    ),
]

SAFE_ENTITIES = [
    "Citizen",
    "Customer",
    "User",
    "Resident",
    "Account Holder",
]


def build_dataset(rows: int, scam_ratio: float, seed: int) -> list[dict[str, str]]:
    """Create synthetic text samples without real personal data."""
    random.seed(seed)
    data: list[dict[str, str]] = []
    scam_count = int(rows * scam_ratio)
    normal_count = rows - scam_count
    for _ in range(scam_count):
        template = random.choice(SCAM_TEMPLATES)
        data.append(_render(template))
    for _ in range(normal_count):
        template = random.choice(NORMAL_TEMPLATES)
        data.append(_render(template))
    random.shuffle(data)
    return data


def _render(template: DialogueTemplate) -> dict[str, str]:
    entity = random.choice(SAFE_ENTITIES)
    text = template.text.replace("Citizen", entity)
    record = {"text": text, "lang": template.lang}
    for index, label in enumerate(LABELS):
        record[label] = str(template.labels[index])
    return record


def write_csv(rows: list[dict[str, str]], output_path: Path) -> None:
    """Write generated rows to CSV with required semantic columns."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["text", "lang", *LABELS]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic scam dialogue dataset.")
    parser.add_argument("--rows", type=int, default=500, help="Number of rows to generate.")
    parser.add_argument("--scam-ratio", type=float, default=0.5, help="Fraction of scam-labeled rows.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic/semantic_dialogues.csv",
        help="Output CSV path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.scam_ratio <= 1.0:
        raise ValueError("scam-ratio must be between 0 and 1.")
    if args.rows <= 0:
        raise ValueError("rows must be positive.")
    data = build_dataset(rows=args.rows, scam_ratio=args.scam_ratio, seed=args.seed)
    out = Path(args.output)
    write_csv(data, out)
    print(f"Wrote {len(data)} synthetic rows to {out}")


if __name__ == "__main__":
    main()
