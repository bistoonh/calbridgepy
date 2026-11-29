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

_DEFAULT_TIME = "00:00:00"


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


def date_time_diff(start_date, end_date, calendar):
    """Calculate date-time differences between two date-time inputs.

    Returns
    -------
    dict
        {"seconds": [...], "formatted": [...]}

    Missing, invalid, or unmatched values produce None in both lists.
    Date-only values are interpreted as midnight.
    """
    starts = _as_list(start_date)
    ends = _as_list(end_date)

    if len(starts) != len(ends):
        raise ValueError(
            "Lengths of start_date and end_date must be equal."
        )

    column = _normalize_calendar(calendar)

    if not starts:
        return {"seconds": [], "formatted": []}

    start_norm = normalize_date(starts)
    end_norm = normalize_date(ends)

    calendar_map = _get_calendar_map()

    if pl is not None:
        # --- Fully Vectorized Polars Implementation (Zero Python Loops) ---
        
        # 1. Create input DataFrame
        input_df = pl.DataFrame({
            "start_raw": [s if s is not None else None for s in start_norm],
            "end_raw": [e if e is not None else None for e in end_norm],
        }, schema={"start_raw": pl.Utf8, "end_raw": pl.Utf8})

        # 2. Split datetime into date and time parts vectorially
        parsed_df = input_df.with_columns(
            start_split=pl.col("start_raw").str.splitn(" ", 2),
            end_split=pl.col("end_raw").str.splitn(" ", 2),
        ).with_columns(
            start_day=pl.col("start_split").struct.field("field_0"),
            start_time=pl.coalesce([pl.col("start_split").struct.field("field_1").str.strip_chars(), pl.lit(_DEFAULT_TIME)]),
            end_day=pl.col("end_split").struct.field("field_0"),
            end_time=pl.coalesce([pl.col("end_split").struct.field("field_1").str.strip_chars(), pl.lit(_DEFAULT_TIME)]),
        ).with_columns(
            start_time=pl.when(pl.col("start_time") == "").then(pl.lit(_DEFAULT_TIME)).otherwise(pl.col("start_time")),
            end_time=pl.when(pl.col("end_time") == "").then(pl.lit(_DEFAULT_TIME)).otherwise(pl.col("end_time")),
        )

        # 3. Parse time components into total seconds after midnight vectorially
        time_parsed = parsed_df.with_columns(
            start_h=pl.col("start_time").str.splitn(":", 3).struct.field("field_0").cast(pl.Int32, strict=False).fill_null(0),
            start_m=pl.col("start_time").str.splitn(":", 3).struct.field("field_1").cast(pl.Int32, strict=False).fill_null(0),
            start_s=pl.col("start_time").str.splitn(":", 3).struct.field("field_2").cast(pl.Int32, strict=False).fill_null(0),
            end_h=pl.col("end_time").str.splitn(":", 3).struct.field("field_0").cast(pl.Int32, strict=False).fill_null(0),
            end_m=pl.col("end_time").str.splitn(":", 3).struct.field("field_1").cast(pl.Int32, strict=False).fill_null(0),
            end_s=pl.col("end_time").str.splitn(":", 3).struct.field("field_2").cast(pl.Int32, strict=False).fill_null(0),
        ).with_columns(
            start_sec=(pl.col("start_h") * 3600 + pl.col("start_m") * 60 + pl.col("start_s")),
            end_sec=(pl.col("end_h") * 3600 + pl.col("end_m") * 60 + pl.col("end_s")),
        )

        # 4. Create mapping dataframe with row indices
        mapping = (
            calendar_map
            .with_row_index("day_index")
            .select(
                pl.col(column).alias("date"),
                pl.col("day_index"),
            )
            .unique(subset="date", keep="first", maintain_order=True)
        )

        # 5. Join mapping for start and end days and compute difference directly
        diff_seconds = (
            time_parsed
            .join(mapping.rename({"date": "start_day", "day_index": "start_idx"}), on="start_day", how="left")
            .join(mapping.rename({"date": "end_day", "day_index": "end_idx"}), on="end_day", how="left")
            .with_columns(
                diff_res=pl.when(pl.col("start_idx").is_not_null() & pl.col("end_idx").is_not_null())
                          .then((pl.col("end_idx") - pl.col("start_idx")) * 86400 + pl.col("end_sec") - pl.col("start_sec"))
                          .otherwise(None)
            )
            .get_column("diff_res")
            .to_list()
        )

    else:
        # --- Pandas / Python Fallback Implementation ---
        def _split_datetime(value):
            if value is None:
                return None, _DEFAULT_TIME
            if " " not in value:
                return value, _DEFAULT_TIME
            date_part, time_part = value.split(" ", 1)
            time_part = time_part.strip() or _DEFAULT_TIME
            return date_part, time_part

        def _to_int_or_zero(value):
            try:
                return int(value)
            except (TypeError, ValueError):
                return 0

        def _time_to_seconds(value):
            parts = str(value).split(":")
            hour = _to_int_or_zero(parts[0]) if len(parts) > 0 else 0
            minute = _to_int_or_zero(parts[1]) if len(parts) > 1 else 0
            second = _to_int_or_zero(parts[2]) if len(parts) > 2 else 0
            return hour * 3600 + minute * 60 + second

        start_split = [_split_datetime(value) for value in start_norm]
        end_split = [_split_datetime(value) for value in end_norm]

        start_days = [item[0] for item in start_split]
        end_days = [item[0] for item in end_split]

        unique_dates = list(dict.fromkeys(
            date for date in start_days + end_days if date is not None
        ))

        mapping = pd.DataFrame(
            {
                "date": calendar_map[column].to_list(),
                "day_index": range(len(calendar_map)),
            }
        ).drop_duplicates(subset=["date"], keep="first")

        matched = pd.DataFrame({"date": unique_dates}).merge(
            mapping, on="date", how="left", sort=False
        )

        date_indices = {
            date: int(index)
            for date, index in zip(matched["date"].tolist(), matched["day_index"].tolist())
            if pd.notna(index)
        }

        diff_seconds = []
        for (start_day, start_time), (end_day, end_time) in zip(start_split, end_split):
            start_index = date_indices.get(start_day)
            end_index = date_indices.get(end_day)

            if start_index is None or end_index is None:
                diff_seconds.append(None)
                continue

            diff_seconds.append(
                (end_index - start_index) * 86400
                + _time_to_seconds(end_time)
                - _time_to_seconds(start_time)
            )

    # Format seconds helper
    def _format_seconds(total_seconds):
        if total_seconds is None:
            return None
        days, remainder = divmod(int(total_seconds), 86400)
        hours, remainder = divmod(remainder, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{days} days {hours:02d}:{minutes:02d}:{seconds:02d}"

    return {
        "seconds": diff_seconds,
        "formatted": [_format_seconds(value) for value in diff_seconds],
    }
