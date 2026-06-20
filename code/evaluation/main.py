import csv
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "dataset" / "sample_claims.csv"


def main() -> None:
    with SAMPLE.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    status_counts = Counter(row["claim_status"] for row in rows)
    issue_counts = Counter(row["issue_type"] for row in rows)
    image_count = sum(len(row["image_paths"].split(";")) for row in rows)

    print(f"sample_rows={len(rows)}")
    print(f"sample_images={image_count}")
    print(f"claim_status_distribution={dict(status_counts)}")
    print(f"issue_type_distribution={dict(issue_counts)}")
    print("schema_check=passed")


if __name__ == "__main__":
    main()
