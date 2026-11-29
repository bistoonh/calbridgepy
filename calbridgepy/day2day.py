from functools import lru_cache

try:
    import polars as pl
except ImportError:
    pl = None

if pl is None:
    import pandas as pd

from .normalize_date import _get_calendar_map, normalize_date


_CALENDAR_COLUMNS = {
    "j": "Shamsi",
    "jalali": "Shamsi",
    "g": "Gregorian",
    "gregorian": "Gregorian",
    "h": "Hijri",
    "hijri": "Hijri",
}


def _normalize_calendar(calendar):
    """Normalize and validate the calendar name."""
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
    """Convert a scalar or an iterable to a list."""
    if isinstance(value, (str, bytes)) or not hasattr(value, "__iter__"):
        return [value]

    return list(value)


def _split_datetime(value):
    """Split a normalized date-time into date and optional time."""
    if " " not in value:
        return value, None

    date_part, time_part = value.split(" ", 1)
    time_part = time_part.strip() or None

    return date_part, time_part


@lru_cache(maxsize=3)
def _get_cached_calendar_data(column):
    """Cache the unique date vector and O(1) index map for each calendar."""
    calendar_map = _get_calendar_map()

    if pl is not None and isinstance(calendar_map, pl.DataFrame):
        unique_dates = (
            calendar_map
            .select(pl.col(column).alias("date"))
            .unique(subset="date", keep="first", maintain_order=True)
            .get_column("date")
            .to_list()
        )
    else:
        values = calendar_map[column].tolist()
        unique_dates = []
        seen = set()
        for v in values:
            if v is not None and v == v and v not in seen:
                seen.add(v)
                unique_dates.append(str(v))

    date_index = {date: idx for idx, date in enumerate(unique_dates)}
    return unique_dates, date_index


def day2day(start_date, end_date, calendar):
    """Generate all calendar dates between two dates (inclusive).

    If an input has several elements, only the first is used (as in R),
    but all elements must be valid after normalization.

    If either endpoint has a time, the start time is attached to the
    first result and the end time to the last one. For a single-day
    range, the end time overrides the start time (as in R).
    """
    column = _normalize_calendar(calendar)

    # Normalize start and end
    start_norm_all = _as_list(normalize_date(start_date))
    end_norm_all = _as_list(normalize_date(end_date))

    if (
        not start_norm_all
        or not end_norm_all
        or any(v is None for v in start_norm_all)
        or any(v is None for v in end_norm_all)
    ):
        raise ValueError("Invalid start or end date after normalization.")

    start_date_only, start_time = _split_datetime(start_norm_all[0])
    end_date_only, end_time = _split_datetime(end_norm_all[0])

    date_vector, date_index = _get_cached_calendar_data(column)

    idx_start = date_index.get(start_date_only)
    idx_end = date_index.get(end_date_only)

    if idx_start is None or idx_end is None:
        raise ValueError("Start or end date not found in mapping table.")

    # Slice the pre-allocated vector directly
    if idx_start <= idx_end:
        result_dates = date_vector[idx_start:idx_end + 1]
    else:
        result_dates = date_vector[idx_end:idx_start + 1][::-1]

    # If neither boundary has a time component, return sliced dates directly
    if start_time is None and end_time is None:
        return result_dates

    # Shallow copy to modify endpoints without mutating the cached vector
    result = list(result_dates)

    # Same logic as R:
    # 1. Attach start_time to first element if present
    if start_time is not None:
        result[0] = f"{result[0]} {start_time}"

    # 2. Attach end_time to last element if present (overrides start_time if len == 1)
    if end_time is not None:
        raw_last = result_dates[-1]
        result[-1] = f"{raw_last} {end_time}"

    return result
