"""Optionally audit the bundled weights and export the complete source table locally."""
import argparse
import hashlib
import io
import re
import csv
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

URL = ("https://delvingbitcoin.org/t/2009-a-5-year-exit-for-the-early-p2pk-coins-"
       "instead-of-a-freeze-and-p2pk-spend-stats-2018-2026/3199")
OUT = Path(__file__).resolve().parents[1] / "data" / "p2pk_monthly.csv"
DIGEST = "c689ffc7cb4b6178cc87b47bde4e6bd974651cd1e37c66a44d23b4242b0aa6a9"
MONTHS = [f"{2018 + i // 12}-{1 + i % 12:02d}" for i in range(96)]


class Table(HTMLParser):
    def __init__(self):
        super().__init__()
        self.row, self.cell, self.series, self.rows = [], None, {}, []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag == "td":
            self.cell = []

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.row.append("".join(self.cell).strip())
            self.cell = None
        if tag != "tr" or len(self.row) != 4:
            return
        if not re.fullmatch(r"20[0-9]{2}-[01][0-9](?:,.*)?", self.row[0]):
            return
        self.rows.append(self.row)
        if self.row[0] in MONTHS:
            month, raw = self.row[:2]
            number = Decimal(raw.replace(",", ""))
            if month in self.series and self.series[month] != number:
                raise ValueError(f"Conflicting rows for {month}")
            self.series[month] = number


def validate(data):
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("The series differs from the bundled sample. Check the original post and data/SOURCES.md.")
    rows = list(csv.DictReader(io.StringIO(data.decode('ascii'))))
    if [r["month"] for r in rows] != MONTHS:
        raise ValueError("Unexpected date range")
    values = [Decimal(r["spent_btc"]) for r in rows]
    if sum(values) != Decimal("48550.20"):
        raise ValueError("Unexpected sample total")
    return [float(v) for v in values]


def parse_table(html):
    parser = Table()
    parser.feed(html)
    parser.close()
    return parser


def extract(html):
    parser = parse_table(html)
    missing = set(MONTHS) - parser.series.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} months. Save the first post as HTML and retry.")
    data = ("month,spent_btc\n" + "".join(
        f"{m},{parser.series[m]:.2f}\n" for m in MONTHS)).encode("ascii")
    validate(data)
    return data


def full_csv(html):
    """Keep all four columns and the source label on an incomplete month."""
    rows = parse_table(html).rows
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError("Missing or duplicate rows in the source table")
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(("month", "spent_btc", "spent_ge50_btc", "inputs"))
    for month, total, large, count in rows:
        a, b = (Decimal(x.replace(",", "")) for x in (total, large))
        n = int(count.replace(",", ""))
        if not (a.is_finite() and b.is_finite() and 0 <= b <= a and n >= 0):
            raise ValueError(f"Unexpected value in {month}")
        writer.writerow((month, str(a), str(b), n))
    return text.getvalue().encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--html", type=Path, help="Use saved HTML instead of downloading the first post")
    cli.add_argument("--full", action="store_true", help="Save all monthly rows and the original HTML under downloads/")
    args = cli.parse_args()
    if args.html:
        raw = args.html.read_bytes()
    else:
        request = Request(URL, headers={"User-Agent": "RobustRewardScheduling-Replication/23"})
        with urlopen(request, timeout=45) as response:
            raw = response.read()
    html = raw.decode("utf-8")
    if args.full:
        table = full_csv(html)
        folder = OUT.parents[1] / "downloads"
        folder.mkdir(exist_ok=True)
        for stem, suffix, payload in (("p2pk-monthly", "csv", table), ("source", "html", raw)):
            target = folder / f"{stem}-{hashlib.sha256(payload).hexdigest()[:12]}.{suffix}"
            if target.exists() and target.read_bytes() != payload:
                raise FileExistsError(target)
            target.write_bytes(payload)
            print(f"Saved {target}")
    recovered = extract(html)
    if recovered != OUT.read_bytes():
        raise SystemExit("Bundled weights do not match the source. No bundled data were modified.")
    print("Verified 96 months, 48550.20 BTC, SHA-256", DIGEST)


if __name__ == "__main__":
    main()
