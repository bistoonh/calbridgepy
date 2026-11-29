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


def _safe_normalize(values):
    """Normalize nonempty values; keep missing values as None."""
    result = [None] * len(values)

    positions = [
        i
        for i, value in enumerate(values)
        if not _is_missing(value) and str(value) != ""
    ]

    if positions:
        normalized = normalize_date([values[i] for i in positions])

        for i, date in zip(positions, normalized):
            result[i] = date

    return result


def date_diff(start_date, end_date, calendar):
    """Return end_date - start_date in calendar days.

    Missing, invalid, or unmatched dates produce None.
    A scalar pair returns a scalar; iterables return a list.
    """
    starts, start_is_scalar = _as_list(start_date)
    ends, end_is_scalar = _as_list(end_date)

    if len(starts) != len(ends):
        raise ValueError(
            "Lengths of start_date and end_date must be equal."
        )

    column = _normalize_calendar(calendar)

    if not starts:
        return []

    both_scalar = start_is_scalar and end_is_scalar

    start_norm = _safe_normalize(starts)
    end_norm = _safe_normalize(ends)

    calendar_map = _get_calendar_map()

    if pl is not None:
        # --- Fully Vectorized Polars Implementation (Zero Python Loops) ---
        
        # 1. Create mapping dataframe with row indices
        mapping = (
            calendar_map
            .with_row_index("day_index")
            .select(
                pl.col(column).alias("date"),
                pl.col("day_index"),
            )
            .unique(subset="date", keep="first", maintain_order=True)
        )

        # 2. Create input dataframe containing start and end dates
        input_df = pl.DataFrame({
            "start_date": [s if s is not None else None for s in start_norm],
            "end_date": [e if e is not None else None for e in end_norm],
        }, schema={"start_date": pl.Utf8, "end_date": pl.Utf8})

        # 3. Join mapping for start/end dates and compute difference directly
        result = (
            input_df
            .join(mapping.rename({"date": "start_date", "day_index": "start_idx"}), on="start_date", how="left")
            .join(mapping.rename({"date": "end_date", "day_index": "end_idx"}), on="end_date", how="left")
            .with_columns(
                diff_res=pl.when(pl.col("start_idx").is_not_null() & pl.col("end_idx").is_not_null())
                          .then(pl.col("end_idx") - pl.col("start_idx"))
                          .otherwise(None)
            )
            .get_column("diff_res")
            .to_list()
        )

    else:
        # --- Pandas / Fallback Vectorized Implementation ---
        unique_dates = list(
            dict.fromkeys(
                date
                for date in start_norm + end_norm
                if date is not None
            )
        )

        if not unique_dates:
            result = [None] * len(starts)
            return result[0] if both_scalar else result

        mapping = pd.DataFrame(
            {
                "date": calendar_map[column].to_list(),
                "day_index": range(len(calendar_map)),
            }
        ).drop_duplicates(subset="date", keep="first")

        matched = pd.DataFrame(
            {"date": unique_dates}
        ).merge(
            mapping,
            on="date",
            how="left",
            sort=False,
        )

        indices = {
            date: int(index) if pd.notna(index) else None
            for date, index in zip(
                matched["date"],
                matched["day_index"],
            )
        }

        result = []
        for start, end in zip(start_norm, end_norm):
            start_index = indices.get(start)
            end_index = indices.get(end)

            if start_index is None or end_index is None:
                result.append(None)
            else:
                result.append(end_index - start_index)

    return result[0] if both_scalar else result
