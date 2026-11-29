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
        dates = (
            pl.concat([calendar_map.get_column(col) for col in _COLUMNS])
            .unique()
            .to_list()
        )
    else:
        dates = pd.unique(
            calendar_map[list(_COLUMNS)].to_numpy().ravel()
        ).tolist()

    return set(dates)


@lru_cache(maxsize=1)
def _get_valid_dates_polars_series():
    """Cache valid dates as a Polars Series for fast `is_in` lookup."""
    if pl is None:
        return None
    return pl.Series("valid_dates", list(_get_valid_dates()), dtype=pl.Utf8)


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


def _normalize_scalar_date(value, valid_dates):
    """Ultra-fast scalar path with zero DataFrame overhead."""
    if _is_missing(value):
        return None

    text = str(value).strip()
    if not text:
        return None

    text = text.replace("/", "-").replace(".", "-")

    if " " in text:
        d_part, t_part = text.split(" ", 1)
        t_part = t_part.strip() or None
    else:
        d_part, t_part = text, None

    if not d_part:
        return None

    norm_d = _normalize_date_part_py(d_part)
    if norm_d not in valid_dates:
        return None

    if t_part is None:
        return norm_d

    norm_t = _normalize_time_part_py(t_part)
    return f"{norm_d} {norm_t}" if norm_t is not None else None


def normalize_date(dates):
    """Normalize date strings to 'YYYY-MM-DD' format, with optional time.

    Supports both Polars and Pandas backends with vectorized acceleration.
    """
    is_scalar = isinstance(dates, str) or _is_missing(dates)
    valid_dates = _get_valid_dates()

    if is_scalar:
        return _normalize_scalar_date(dates, valid_dates)

    if hasattr(dates, "tolist"):
        raw_list = dates.tolist()
    else:
        raw_list = list(dates)

    if not raw_list:
        return []

    if pl is not None:
        raw_values = [None if _is_missing(v) else str(v) for v in raw_list]
        valid_series = _get_valid_dates_polars_series()

        df = pl.DataFrame({"raw": raw_values}, schema={"raw": pl.Utf8})

        # 1. Clean delimiters and split date/time
        cleaned = (
            df.with_columns(
                cleaned_raw=pl.col("raw")
                .str.strip_chars()
                .str.replace_all("/", "-")
                .str.replace_all(r"\.", "-")
            )
            .with_columns(
                split_parts=pl.col("cleaned_raw").str.splitn(" ", 2)
            )
            .with_columns(
                date_raw=pl.col("split_parts").struct.field("field_0"),
                time_raw=pl.col("split_parts").struct.field("field_1").str.strip_chars(),
            )
            .drop("split_parts")
        )

        # 2. Date parsing (Fast vectorized branches)
        # Handling: YYYYMMDD, YYYYMM, and hyphenated dates (YYYY-M-D or YYYY-M)
        d_parts = pl.col("date_raw").str.split("-")
        p0 = d_parts.list.get(0)
        p1 = d_parts.list.get(1)
        p2 = d_parts.list.get(2)

        hyphen_norm = (
            pl.when(d_parts.list.len() == 3)
            .then(
                p0 + "-" + p1.str.zfill(2) + "-" + p2.str.zfill(2)
            )
            .when(d_parts.list.len() == 2)
            .then(
                p0 + "-" + p1.str.zfill(2) + "-01"
            )
            .otherwise(pl.col("date_raw"))
        )

        norm_d = (
            pl.when(pl.col("date_raw").is_null() | (pl.col("date_raw") == ""))
            .then(None)
            .when(pl.col("date_raw").str.contains(r"^[0-9]{8}$"))
            .then(
                pl.col("date_raw").str.slice(0, 4)
                + "-"
                + pl.col("date_raw").str.slice(4, 2)
                + "-"
                + pl.col("date_raw").str.slice(6, 2)
            )
            .when(pl.col("date_raw").str.contains(r"^[0-9]{6}$"))
            .then(
                pl.col("date_raw").str.slice(0, 4)
                + "-"
                + pl.col("date_raw").str.slice(4, 2)
                + "-01"
            )
            .when(pl.col("date_raw").str.contains(r"^[0-9]{4}-[0-9]{1,2}(?:-[0-9]{1,2})?$"))
            .then(hyphen_norm)
            .otherwise(pl.col("date_raw"))
        )

        # 3. Time parsing
        t_parts = pl.col("time_raw").str.split(":")
        t0 = t_parts.list.get(0).cast(pl.Int64, strict=False)
        t1 = pl.coalesce([t_parts.list.get(1).cast(pl.Int64, strict=False), pl.lit(0)])
        t2 = pl.coalesce([t_parts.list.get(2).cast(pl.Int64, strict=False), pl.lit(0)])

        time_is_valid = (
            pl.col("time_raw").is_not_null()
            & (pl.col("time_raw") != "")
            & (t_parts.list.len() >= 1)
            & (t_parts.list.len() <= 3)
            & t0.is_between(0, 23)
            & t1.is_between(0, 59)
            & t2.is_between(0, 59)
        )

        norm_t = (
            t0.cast(pl.Utf8).str.zfill(2)
            + ":"
            + t1.cast(pl.Utf8).str.zfill(2)
            + ":"
            + t2.cast(pl.Utf8).str.zfill(2)
        )

        # 4. Assemble and check against valid dates
        res_df = cleaned.with_columns(
            norm_d=norm_d,
            time_is_valid=time_is_valid,
            norm_t=norm_t,
        ).with_columns(
            date_is_valid=pl.col("norm_d").is_in(valid_series)
        )

        final_col = (
            pl.when(pl.col("raw").is_null() | (~pl.col("date_is_valid")))
            .then(None)
            .when(pl.col("time_raw").is_null() | (pl.col("time_raw") == ""))
            .then(pl.col("norm_d"))
            .when(pl.col("time_is_valid"))
            .then(pl.col("norm_d") + " " + pl.col("norm_t"))
            .otherwise(None)
        )

        return res_df.select(final_res=final_col).get_column("final_res").to_list()

    else:
        append = []
        for value in raw_list:
            append.append(_normalize_scalar_date(value, valid_dates))
        return append
