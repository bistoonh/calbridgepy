from functools import lru_cache

try:
    import polars as pl
except ImportError:
    pl = None

if pl is None:
    import pandas as pd

from .normalize_date import _get_calendar_map, _is_missing, normalize_date


_CALENDAR_COLUMNS = {
    "j": "Shamsi",
    "jalali": "Shamsi",
    "g": "Gregorian",
    "gregorian": "Gregorian",
    "h": "Hijri",
    "hijri": "Hijri",
}


def _normalize_calendar(calendar):
    if not isinstance(calendar, str):
        raise ValueError(
            "Unsupported calendar type. Use 'jalali'/'j', "
            "'gregorian'/'g', or 'hijri'/'h'."
        )

    column = _CALENDAR_COLUMNS.get(calendar.lower())

    if column is None:
        raise ValueError(
            "Unsupported calendar type. Use 'jalali'/'j', "
            "'gregorian'/'g', or 'hijri'/'h'."
        )

    return column


def _as_list(value):
    """Accept either one date or an iterable of dates."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return [value], True

    return list(value), False


@lru_cache(maxsize=3)
def _get_date_index_dict(column):
    """Pre-compute date to day index mapping for O(1) lookups."""
    calendar_map = _get_calendar_map()
    if pl is not None:
        dates = calendar_map.get_column(column).to_list()
    else:
        dates = calendar_map[column].tolist()

    # Built in reverse order so the first occurrence index wins
    mapping = {}
    total = len(dates)
    for i in range(total - 1, -1, -1):
        mapping[dates[i]] = i
    return mapping


@lru_cache(maxsize=3)
def _get_polars_index_mapping(column):
    """Cached mapping dataframe with day indices for Polars joins."""
    calendar_map = _get_calendar_map()
    return (
        calendar_map
        .with_row_index("day_index")
        .select(
            pl.col(column).alias("date"),
            pl.col("day_index").cast(pl.Int64),
        )
        .unique(subset="date", keep="first", maintain_order=True)
    )


def date_diff(start_date, end_date, calendar):
    """Return end_date - start_date in calendar days.

    Missing, invalid, or unmatched dates produce None.
    A scalar pair returns a scalar; iterables return a list.
    """
    column = _normalize_calendar(calendar)

    starts, start_is_scalar = _as_list(start_date)
    ends, end_is_scalar = _as_list(end_date)

    if len(starts) != len(ends):
        raise ValueError(
            "Lengths of start_date and end_date must be equal."
        )

    if not starts:
        return []

    both_scalar = start_is_scalar and end_is_scalar

    # --- 1. Ultra-fast scalar path ---
    if both_scalar:
        s_val = starts[0]
        e_val = ends[0]
        if _is_missing(s_val) or _is_missing(e_val) or s_val == "" or e_val == "":
            return None

        s_norm = normalize_date(s_val)
        e_norm = normalize_date(e_val)
        if s_norm is None or e_norm is None:
            return None

        # Extract only the date part if time component is attached
        s_date = s_norm.split(" ", 1)[0]
        e_date = e_norm.split(" ", 1)[0]

        idx_map = _get_date_index_dict(column)
        s_idx = idx_map.get(s_date)
        e_idx = idx_map.get(e_date)

        if s_idx is None or e_idx is None:
            return None
        return e_idx - s_idx

    # --- 2. Vectorized list / array path ---
    # Normalize inputs while preserving positions
    s_clean = [None if (_is_missing(x) or str(x) == "") else x for x in starts]
    e_clean = [None if (_is_missing(x) or str(x) == "") else x for x in ends]

    s_norm = normalize_date(s_clean)
    e_norm = normalize_date(e_clean)

    if pl is not None:
        mapping = _get_polars_index_mapping(column)

        # Prepare start and end series, extracting the date part
        df = pl.DataFrame({
            "s_raw": s_norm,
            "e_raw": e_norm,
        }, schema={"s_raw": pl.Utf8, "e_raw": pl.Utf8}).with_columns(
            s_date=pl.col("s_raw").str.splitn(" ", 2).struct.field("field_0"),
            e_date=pl.col("e_raw").str.splitn(" ", 2).struct.field("field_0"),
        )

        result = (
            df
            .join(mapping.rename({"date": "s_date", "day_index": "s_idx"}), on="s_date", how="left")
            .join(mapping.rename({"date": "e_date", "day_index": "e_idx"}), on="e_date", how="left")
            .with_columns(
                diff_res=pl.when(
                    pl.col("s_idx").is_not_null() & pl.col("e_idx").is_not_null()
                )
                .then(pl.col("e_idx") - pl.col("s_idx"))
                .otherwise(None)
            )
            .get_column("diff_res")
            .to_list()
        )
        return result

    else:
        # Fallback using cached dictionary (faster than pandas merge)
        idx_map = _get_date_index_dict(column)
        result = []
        append = result.append
        for s, e in zip(s_norm, e_norm):
            if s is None or e is None:
                append(None)
                continue
            s_d = s.split(" ", 1)[0]
            e_d = e.split(" ", 1)[0]
            s_idx = idx_map.get(s_d)
            e_idx = idx_map.get(e_d)
            if s_idx is None or e_idx is None:
                append(None)
            else:
                append(e_idx - s_idx)

        return result
