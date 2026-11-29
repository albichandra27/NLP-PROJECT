"""Small, dependency-light helpers for Excel report exports."""
from __future__ import annotations

from io import BytesIO
import re
from typing import Mapping

import pandas as pd


def build_xlsx_bytes(sheets: Mapping[str, pd.DataFrame]) -> bytes:
    """Serialize named DataFrames to an XLSX workbook in memory.

    Excel sheet names are limited to 31 characters and cannot contain the
    characters ``[]:*?/\\``. Names are sanitized and made unique.
    """
    if not sheets:
        raise ValueError("Minimal satu tabel diperlukan untuk membuat workbook XLSX.")

    buffer = BytesIO()
    used_names: set[str] = set()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for requested_name, frame in sheets.items():
            base = re.sub(r"[\[\]:*?/\\]", "_", str(requested_name)).strip(" '") or "Sheet"
            base = base[:31]
            name = base
            suffix = 1
            while name.casefold() in used_names:
                marker = f"_{suffix}"
                name = f"{base[:31 - len(marker)]}{marker}"
                suffix += 1
            used_names.add(name.casefold())
            safe_frame = frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame(frame)
            safe_frame.to_excel(writer, sheet_name=name, index=False)

    return buffer.getvalue()
