"""Reading the CSV a visitor uploads"""

import io
from typing import Optional, Tuple

import pandas as pd

MAX_ROWS = 200_000


def read_sales_csv(content: bytes) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Returns (data, None), or (None, a message that tells the visitor what to fix)"""
    try:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("cp1252")  # saved by an older Excel
        data = pd.read_csv(io.StringIO(text), nrows=MAX_ROWS + 1)
        if len(data.columns) == 1 and ";" in data.columns[0]:  # Excel in many European countries
            data = pd.read_csv(io.StringIO(text), sep=";", nrows=MAX_ROWS + 1)
    except Exception:
        return None, "This file could not be read as a CSV. In Excel, use Save As and choose CSV."
    data.columns = [str(c).strip().lower() for c in data.columns]
    missing = [c for c in ("date", "sales") if c not in data.columns]
    if missing:
        return None, f"The file has no column called {' or '.join(missing)}. Please rename the column and upload again."
    if data.empty:
        return None, "The file has column names but no rows."
    if len(data) > MAX_ROWS:
        return None, f"The file has more than {MAX_ROWS:,} rows. Please upload a smaller one."
    return data.loc[:, ~data.columns.duplicated()], None
