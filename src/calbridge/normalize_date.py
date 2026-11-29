import math
import pickle
import re
from functools import lru_cache
from importlib.resources import files

try:
    import polars as pl
except ImportError:
    pl = None

if pl is None:
    import pandas as pd


_DATE_8 = re.compile(r"^[0-9]{8}$")
_DATE_6 = re.compile(r"^[0-9]{6}$")
_DATE_PADDED = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_DATE_PARTIAL = re.compile(r"^[0-9]{4}-[0-9]{1,2}(?:-[0-9]{1,2})?$")

_COLUMNS = ("Shamsi", "Gregorian", "Hijri")


@lru_cache(maxsize=1)
def _get_calendar_map():
    """Load the bundled mapping once, using the available backend.

    All columns are cast to strings.
    """
    resource = files("calbridge").joinpath("data", "calendar_map.pkl")

    with resource.open("rb") as f:
        data = pickle.load(f)

    try:
        missing = [col for col in _COLUMNS if col not in data]
        if missing:
            raise KeyError(missing)
        columns = {
            col: [str(x) for x in list(data[col])] for col in _COLUMNS
        }
    except (TypeError, KeyError):
        raise ValueError(
            "calendar_map.pkl must contain Shamsi, Gregorian, "
            "and Hijri columns."
        )

    if pl is not None:
        return pl.DataFrame(columns).with_columns(
            [pl.col(col).cast(pl.Utf8) for col in _COLUMNS]
        )

    return pd.DataFrame(columns).astype(str)


@lru_cache(maxsize=1)
def _get_valid_dates():
    """Cache the valid dates across all three calendars as a set."""
    calendar_map = _get_calendar_map()

    if pl is not None:
        dates = pl.concat(
            [calendar_map.get_column(col) for col in _COLUMNS]
        ).unique().to_list()
    else:
        dates = pd.unique(
            calendar_map[list(_COLUMNS)].to_numpy().ravel()
        ).tolist()

    return set(dates)


def _is_missing(value):
    """Return True for None, NaN, pandas NA and NaT."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return type(value).__name__ in ("NAType", "NaTType")


def _normalize_date_part_py(value):
    """Fallback Python helper for scalar or pandas normalization."""
    if _DATE_8.fullmatch(value):
        return f"{value[:4]}-{value[4:6]}-{value[6:8]}"
    if _DATE_6.fullmatch(value):
        return f"{value[:4]}-{value[4:6]}-01"
    if _DATE_PADDED.fullmatch(value) or _DATE_PARTIAL.fullmatch(value):
        parts = value.split("-")
        year = parts[0]
        month = int(parts[1])
        day = int(parts[2]) if len(parts) == 3 else 1
        return f"{year}-{month:02d}-{day:02d}"
    return value


def _normalize_time_part_py(value):
    """Fallback Python helper for time normalization."""
    parts = value.split(":")
    try:
        hour = int(parts[0])
        minute = int(parts[1]) if len(parts) > 1 else 0
        second = int(parts[2]) if len(parts) > 2 else 0
    except (TypeError, ValueError):
        return None

    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return None

    return f"{hour:02d}:{minute:02d}:{second:02d}"


def normalize_date(dates):
    """Normalize date strings to 'YYYY-MM-DD' format, with optional time.

    Supports both Polars and Pandas backends with vectorized acceleration.
    """
    is_scalar = isinstance(dates, str) or _is_missing(dates)
    if is_scalar:
        raw_list = [dates]
    elif hasattr(dates, "tolist"):
        raw_list = dates.tolist()
    else:
        raw_list = list(dates)

    if not raw_list:
        return []

    valid_dates = _get_valid_dates()

    if pl is not None:
        # --- Fully Vectorized Polars Implementation (Zero Python Loops) ---
        
        # 1. Create input DataFrame and clean string characters
        df = pl.DataFrame({"raw": [str(v) if not _is_missing(v) else None for v in raw_list]}, schema={"raw": pl.Utf8})
        
        cleaned = df.with_columns(
            cleaned_raw=pl.col("raw")
            .str.strip_chars()
            .str.replace_all("/", "-")
            .str.replace_all(r"\.", "-")
        )
        
        # 2. Split into date and time parts
        split_df = cleaned.with_columns(
            date_part=pl.col("cleaned_raw").str.splitn(" ", 2).struct.field("field_0"),
            time_part=pl.col("cleaned_raw").str.splitn(" ", 2).struct.field("field_1"),
        )
        
        # 3. Vectorized date formatting rules
        norm_df = split_df.with_columns(
            norm_d=pl.when(pl.col("date_part").str.contains(r"^[0-9]{8}$"))
                    .then(pl.col("date_part").str.slice(0, 4) + "-" + pl.col("date_part").str.slice(4, 2) + "-" + pl.col("date_part").str.slice(6, 2))
                    .when(pl.col("date_part").str.contains(r"^[0-9]{6}$"))
                    .then(pl.col("date_part").str.slice(0, 4) + "-" + pl.col("date_part").str.slice(4, 2) + "-01")
                    .otherwise(pl.col("date_part"))
        )
        
        # 4. Check validity by joining with valid dates DataFrame
        valid_df = pl.DataFrame({"norm_d": list(valid_dates)}, schema={"norm_d": pl.Utf8}).with_columns(is_valid=pl.lit(True))
        
        joined = norm_df.join(valid_df, on="norm_d", how="left")
        
        # 5. Build final vector and extract list directly
        result = (
            joined
            .with_columns(
                final_res=pl.when(pl.col("raw").is_null() | pl.col("is_valid").is_null())
                          .then(None)
                          .when(pl.col("time_part").is_null() | (pl.col("time_part") == ""))
                          .then(pl.col("norm_d"))
                          .otherwise(pl.col("norm_d") + " " + pl.col("time_part").str.strip_chars())
            )
            .get_column("final_res")
            .to_list()
        )
        return result[0] if is_scalar else result

    else:
        # --- Pandas / Pure Python Fallback ---
        result = []
        for value in raw_list:
            if _is_missing(value):
                result.append(None)
                continue

            text = str(value).strip().replace("/", "-").replace(".", "-")
            if " " in text:
                d_part, t_part = text.split(" ", 1)
                t_part = t_part.strip() or None
            else:
                d_part, t_part = text, None

            if not d_part:
                result.append(None)
                continue

            norm_d = _normalize_date_part_py(d_part)
            if norm_d not in valid_dates:
                result.append(None)
                continue

            if t_part is None:
                result.append(norm_d)
            else:
                norm_t = _normalize_time_part_py(t_part)
                result.append(f"{norm_d} {norm_t}" if norm_t is not None else None)

        return result[0] if is_scalar else result
