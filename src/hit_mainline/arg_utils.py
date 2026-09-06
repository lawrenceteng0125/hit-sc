from __future__ import annotations

from typing import List


def parse_csv_str_list(raw: str) -> List[str]:
    return [str(x).strip() for x in str(raw).split(",") if str(x).strip() != ""]


def parse_csv_float_list(raw: str) -> List[float]:
    return [float(x) for x in parse_csv_str_list(raw)]


def parse_csv_int_list(raw: str) -> List[int]:
    return [int(x) for x in parse_csv_str_list(raw)]


def parse_csv_bool_list(raw: str) -> List[bool]:
    out: List[bool] = []
    for token in parse_csv_str_list(raw):
        key = str(token).strip().lower()
        if key in {"1", "true", "t", "yes", "y", "on"}:
            out.append(True)
        elif key in {"0", "false", "f", "no", "n", "off"}:
            out.append(False)
        else:
            raise ValueError(
                f"Unsupported boolean token '{token}' in CSV boolean list; "
                "use true/false, 1/0, yes/no, or on/off."
            )
    return out
