"""Offline checks for snapshot integrity and optional full-table export."""
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fetch_history import OUT, validate, extract, full_csv


class SourceChecks(unittest.TestCase):
    def test_snapshot(self):
        for line in (ROOT / "data/SHA256SUMS").read_text().splitlines():
            digest, relative = line.split()
            self.assertEqual(sha256((ROOT / relative).read_bytes()).hexdigest(), digest)
        self.assertEqual(len(validate(OUT.read_bytes())), 96)
        with self.assertRaises(ValueError):
            validate(OUT.read_bytes() + b"changed")

    def test_optional_export(self):
        # This synthetic table includes a partial final month and a thousands separator.
        def make_row(cells):
            return "<tr>" + "".join("<td>" + c + "</td>" for c in cells) + "</tr>"
        data = OUT.read_bytes()
        source = [make_row([m, v, "0.00", "1"]) for m, v in
                  list(csv.reader(StringIO(data.decode())))[1:]]
        source.append(make_row(["2026-12, to 4 Dec", "1,300.01", "1,250.00", "1,234"]))
        html = "<table>" + "".join(source) + "</table>"
        self.assertEqual(extract(html), data)
        parsed = list(csv.reader(StringIO(full_csv(html).decode())))
        self.assertEqual(len(parsed), 98)
        self.assertEqual(parsed[-1], ["2026-12, to 4 Dec", "1300.01", "1250.00", "1234"])
        with self.assertRaises(ValueError):
            extract(html.replace(source[0], ""))
