"""CSV files people may really upload to the app"""

import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, "ui", "utils", "uploads.py")
if not os.path.exists(PATH):
    pytest.skip("the ui folder is not part of this environment", allow_module_level=True)
spec = importlib.util.spec_from_file_location("uploads", PATH)
uploads = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uploads)


@pytest.mark.parametrize("content", [
    b"date,sales\n2021-03-01,5\n",
    b"\xef\xbb\xbf Date , SALES \n2021-03-01,5\n",        # Excel's UTF-8 marker, spaces, capitals
    b"date;sales\n2021-03-01;5\n",                         # semicolons
    "date,sales,note\n2021-03-01,5,caf\u00e9\n".encode("cp1252"),
])
def test_readable_files(content):
    data, error = uploads.read_sales_csv(content)
    assert error is None and data["sales"].tolist() == [5]


@pytest.mark.parametrize("content, message", [
    (b"", "could not be read"),
    (b"PK\x03\x04\x00\x81\x8d", "could not be read|no column"),  # an Excel file renamed to .csv
    (b"day,amount\n1,2\n", "no column called date or sales"),
    (b"date,sales\n", "no rows"),
])
def test_unusable_files_explain_what_to_fix(content, message):
    data, error = uploads.read_sales_csv(content)
    assert data is None
    assert any(part in error for part in message.split("|"))


def test_very_long_files_are_refused(monkeypatch):
    monkeypatch.setattr(uploads, "MAX_ROWS", 2)
    assert "more than 2 rows" in uploads.read_sales_csv(b"date,sales\n" + b"2021-03-01,5\n" * 3)[1]
