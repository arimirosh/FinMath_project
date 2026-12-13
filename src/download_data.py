import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FRED_URL = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?"
    "id=SP500&cosd=2020-01-01&coed=2025-12-31"
)


def main():
    target = ROOT / "data" / "sp500_fred.csv"
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        print(f"Using existing data: {target}")
    else:
        with urlopen(FRED_URL, timeout=90) as response:
            payload = response.read()
        if not payload.startswith(b"observation_date,SP500"):
            raise ValueError("The FRED response did not contain the expected S&P 500 CSV")
        temporary = target.with_suffix(".csv.tmp")
        temporary.write_bytes(payload)
        temporary.replace(target)

    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"SHA-256: {digest}")
    summary_path = ROOT / "results" / "data_summary.json"
    if summary_path.exists():
        expected = json.loads(summary_path.read_text(encoding="utf-8"))["file_sha256"]
        print(f"Matches archived data: {digest == expected}")


if __name__ == "__main__":
    main()
