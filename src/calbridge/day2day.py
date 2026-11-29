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


def _get_date_vector(calendar_map, column):
    """Extract the selected date column as a list of strings."""
    if pl is not None and isinstance(calendar_map, pl.DataFrame):
        values = calendar_map.get_column(column).to_list()
    else:
        values = calendar_map[column].tolist()

    return [
        value if isinstance(value, str)
        else None if value is None or value != value
        else str(value)
        for value in values
    ]


def _build_date_index(date_vector):
    """Build date -> zero-based row index (first match wins, like R)."""
    index = {}

    for position, date in enumerate(date_vector):
        if date is not None and date not in index:
            index[date] = position

    return index


def day2day(start_date, end_date, calendar):
    """Generate all calendar dates between two dates (inclusive).

    If an input has several elements, only the first is used (as in R),
    but all elements must be valid after normalization.

    If either endpoint has a time, the start time is attached to the
    first result and the end time to the last one. For a single-day
    range, the end time overrides the start time (as in R).
    """
    column = _normalize_calendar(calendar)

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

    calendar_map = _get_calendar_map()

    if pl is not None and isinstance(calendar_map, pl.DataFrame):
        # --- Polars Optimized Index Lookup ---
        mapping = (
            calendar_map
            .with_row_index("day_index")
            .select(
                pl.col(column).alias("date"),
                pl.col("day_index"),
            )
            .unique(subset="date", keep="first", maintain_order=True)
        )
        
        # Fast dictionary conversion from Polars DataFrame
        date_index = dict(zip(
            mapping.get_column("date").to_list(),
            mapping.get_column("day_index").to_list()
        ))
        date_vector = mapping.get_column("date").to_list()
    else:
        date_vector = _get_date_vector(calendar_map, column)
        date_index = _build_date_index(date_vector)

    idx_start = date_index.get(start_date_only)
    idx_end = date_index.get(end_date_only)

    if idx_start is None or idx_end is None:
        raise ValueError("Start or end date not found in mapping table.")

    if idx_start <= idx_end:
        result_dates = date_vector[idx_start:idx_end + 1]
    else:
        result_dates = date_vector[idx_end:idx_start + 1][::-1]

    if start_time is None and end_time is None:
        return result_dates

    # Same order as R: set first, then last (last overrides if n == 1).
    times = [None] * len(result_dates)
    times[0] = start_time
    times[-1] = end_time

    return [
        date if time is None else f"{date} {time}"
        for date, time in zip(result_dates, times)
    ]
