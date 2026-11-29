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
        return [value], True

    return list(value), False


def _split_datetime(value):
    """Split normalized datetime into date part and time part."""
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


def _format_seconds(total_seconds):
    if total_seconds is None:
        return None
    days, remainder = divmod(int(total_seconds), 86400)
    hours, remainder = divmod(remainder, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{days} days {hours:02d}:{minutes:02d}:{seconds:02d}"


@lru_cache(maxsize=3)
def _get_date_index_dict(column):
    """Cache date -> row index for O(1) lookup."""
    calendar_map = _get_calendar_map()

    if pl is not None:
        dates = calendar_map.get_column(column).to_list()
    else:
        dates = calendar_map[column].tolist()

    mapping = {}
    for i in range(len(dates) - 1, -1, -1):
        mapping[dates[i]] = i

    return mapping


@lru_cache(maxsize=3)
def _get_polars_index_mapping(column):
    """Cached Polars mapping dataframe for joins."""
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


def date_time_diff(start_date, end_date, calendar):
    """Calculate date-time differences between two date-time inputs.

    Returns
    -------
    dict
        {"seconds": [...], "formatted": [...]}

    Missing, invalid, or unmatched values produce None in both lists.
    Date-only values are interpreted as midnight.
    """
    starts, start_is_scalar = _as_list(start_date)
    ends, end_is_scalar = _as_list(end_date)

    if len(starts) != len(ends):
        raise ValueError(
            "Lengths of start_date and end_date must be equal."
        )

    column = _normalize_calendar(calendar)

    if not starts:
        return {"seconds": [], "formatted": []}

    both_scalar = start_is_scalar and end_is_scalar

    # --- Ultra-fast scalar path ---
    if both_scalar:
        start_norm = normalize_date(starts[0])
        end_norm = normalize_date(ends[0])

        if start_norm is None or end_norm is None:
            diff_seconds = [None]
            return {
                "seconds": diff_seconds,
                "formatted": [_format_seconds(None)],
            }

        start_day, start_time = _split_datetime(start_norm)
        end_day, end_time = _split_datetime(end_norm)

        idx_map = _get_date_index_dict(column)
        start_idx = idx_map.get(start_day)
        end_idx = idx_map.get(end_day)

        if start_idx is None or end_idx is None:
            diff_seconds = [None]
        else:
            diff_seconds = [
                (end_idx - start_idx) * 86400
                + _time_to_seconds(end_time)
                - _time_to_seconds(start_time)
            ]

        return {
            "seconds": diff_seconds,
            "formatted": [_format_seconds(diff_seconds[0])],
        }

    # --- Batch path ---
    start_norm = normalize_date(starts)
    end_norm = normalize_date(ends)

    if pl is not None:
        input_df = pl.DataFrame(
            {
                "start_raw": start_norm,
                "end_raw": end_norm,
            },
            schema={"start_raw": pl.Utf8, "end_raw": pl.Utf8},
        )

        parsed_df = input_df.with_columns(
            start_split=pl.col("start_raw").str.splitn(" ", 2),
            end_split=pl.col("end_raw").str.splitn(" ", 2),
        ).with_columns(
            start_day=pl.col("start_split").struct.field("field_0"),
            start_time=pl.coalesce(
                [
                    pl.col("start_split").struct.field("field_1").str.strip_chars(),
                    pl.lit(_DEFAULT_TIME),
                ]
            ),
            end_day=pl.col("end_split").struct.field("field_0"),
            end_time=pl.coalesce(
                [
                    pl.col("end_split").struct.field("field_1").str.strip_chars(),
                    pl.lit(_DEFAULT_TIME),
                ]
            ),
        ).with_columns(
            start_time=pl.when(pl.col("start_time") == "")
            .then(pl.lit(_DEFAULT_TIME))
            .otherwise(pl.col("start_time")),
            end_time=pl.when(pl.col("end_time") == "")
            .then(pl.lit(_DEFAULT_TIME))
            .otherwise(pl.col("end_time")),
        )

        time_parsed = parsed_df.with_columns(
            start_parts=pl.col("start_time").str.splitn(":", 3),
            end_parts=pl.col("end_time").str.splitn(":", 3),
        ).with_columns(
            start_h=pl.col("start_parts").struct.field("field_0").cast(pl.Int32, strict=False).fill_null(0),
            start_m=pl.col("start_parts").struct.field("field_1").cast(pl.Int32, strict=False).fill_null(0),
            start_s=pl.col("start_parts").struct.field("field_2").cast(pl.Int32, strict=False).fill_null(0),
            end_h=pl.col("end_parts").struct.field("field_0").cast(pl.Int32, strict=False).fill_null(0),
            end_m=pl.col("end_parts").struct.field("field_1").cast(pl.Int32, strict=False).fill_null(0),
            end_s=pl.col("end_parts").struct.field("field_2").cast(pl.Int32, strict=False).fill_null(0),
        ).with_columns(
            start_sec=(pl.col("start_h") * 3600 + pl.col("start_m") * 60 + pl.col("start_s")),
            end_sec=(pl.col("end_h") * 3600 + pl.col("end_m") * 60 + pl.col("end_s")),
        ).drop(
            "start_split", "end_split", "start_parts", "end_parts"
        )

        mapping = _get_polars_index_mapping(column)

        diff_seconds = (
            time_parsed
            .join(
                mapping.rename({"date": "start_day", "day_index": "start_idx"}),
                on="start_day",
                how="left",
            )
            .join(
                mapping.rename({"date": "end_day", "day_index": "end_idx"}),
                on="end_day",
                how="left",
            )
            .with_columns(
                diff_res=pl.when(
                    pl.col("start_idx").is_not_null() & pl.col("end_idx").is_not_null()
                )
                .then(
                    (pl.col("end_idx") - pl.col("start_idx")) * 86400
                    + pl.col("end_sec")
                    - pl.col("start_sec")
                )
                .otherwise(None)
            )
            .get_column("diff_res")
            .to_list()
        )

    else:
        idx_map = _get_date_index_dict(column)

        diff_seconds = []
        append = diff_seconds.append

        for start_value, end_value in zip(start_norm, end_norm):
            if start_value is None or end_value is None:
                append(None)
                continue

            start_day, start_time = _split_datetime(start_value)
            end_day, end_time = _split_datetime(end_value)

            start_idx = idx_map.get(start_day)
            end_idx = idx_map.get(end_day)

            if start_idx is None or end_idx is None:
                append(None)
                continue

            append(
                (end_idx - start_idx) * 86400
                + _time_to_seconds(end_time)
                - _time_to_seconds(start_time)
            )

    return {
        "seconds": diff_seconds,
        "formatted": [_format_seconds(value) for value in diff_seconds],
    }
