from functools import lru_cache
from .normalize_date import _get_calendar_map, normalize_date

try:
    import polars as pl
except ImportError:
    pl = None

if pl is None:
    import pandas as pd


_CALENDARS = {
    "j": "Shamsi",
    "jalali": "Shamsi",
    "g": "Gregorian",
    "gregorian": "Gregorian",
    "h": "Hijri",
    "hijri": "Hijri",
}


def _normalize_calendar(name):
    """Validate and normalize calendar name input."""
    if not isinstance(name, str) or name.lower() not in _CALENDARS:
        raise ValueError(
            "Unsupported calendar type. Use 'jalali'/'j', "
            "'gregorian'/'g', or 'hijri'/'h'."
        )
    return _CALENDARS[name.lower()]


def _is_scalar(x):
    """Check if input is a scalar value."""
    return isinstance(x, (str, bytes)) or not hasattr(x, "__iter__")


@lru_cache(maxsize=12)
def _get_scalar_dict(from_col, to_col):
    """Cache O(1) Python dictionary for lightning-fast scalar lookups."""
    calendar_map = _get_calendar_map()
    if pl is not None:
        src = calendar_map.get_column(from_col).to_list()
        dst = calendar_map.get_column(to_col).to_list()
    else:
        src = calendar_map[from_col].tolist()
        dst = calendar_map[to_col].tolist()
    
    # Built in reverse order so the first occurrence wins (equivalent to keep='first')
    mapping = {}
    for k, v in zip(reversed(src), reversed(dst)):
        mapping[k] = v
    return mapping


@lru_cache(maxsize=12)
def _get_polars_mapping(from_col, to_col):
    """Pre-computed cached unique mapping table for Polars join."""
    calendar_map = _get_calendar_map()
    return calendar_map.select(
        pl.col(from_col).alias("date"),
        pl.col(to_col).alias("converted"),
    ).unique(subset="date", keep="first", maintain_order=True)


@lru_cache(maxsize=12)
def _get_pandas_mapping(from_col, to_col):
    """Pre-computed cached unique mapping table for Pandas merge."""
    calendar_map = _get_calendar_map()
    return (
        calendar_map[[from_col, to_col]]
        .rename(columns={from_col: "date", to_col: "converted"})
        .drop_duplicates(subset="date", keep="first")
    )


def convert_date(dates, from_cal, to_cal):
    """Convert dates between Shamsi, Gregorian, and Hijri calendars.

    Parameters:
    -----------
    dates : str, list, or array-like
        Date strings or timestamps to convert.
    from_cal : str
        Source calendar ('jalali'/'j', 'gregorian'/'g', 'hijri'/'h').
    to_cal : str
        Target calendar ('jalali'/'j', 'gregorian'/'g', 'hijri'/'h').

    Returns:
    --------
    str, list, or None
        Converted date(s) preserving time components if present.
    """
    from_col = _normalize_calendar(from_cal)
    to_col = _normalize_calendar(to_cal)

    if from_col == to_col:
        raise ValueError("'from' and 'to' calendars must be different.")

    is_scalar = _is_scalar(dates)

    # 1. Fast path for scalar input
    if is_scalar:
        norm_val = normalize_date(dates)
        if norm_val is None:
            return None

        scalar_map = _get_scalar_dict(from_col, to_col)
        if " " in norm_val:
            d_part, t_part = norm_val.split(" ", 1)
            converted = scalar_map.get(d_part)
            return f"{converted} {t_part}" if converted is not None else None
        else:
            return scalar_map.get(norm_val)

    # 2. Vectorized list / array path
    values = normalize_date(dates)
    if not values:
        return []

    if pl is not None:
        df_input = pl.DataFrame({"original": values}, schema={"original": pl.Utf8})
        split_df = df_input.with_columns(
            split_struct=pl.col("original").str.splitn(" ", 2)
        ).with_columns(
            date=pl.col("split_struct").struct.field("field_0"),
            time=pl.col("split_struct").struct.field("field_1"),
        ).drop("split_struct")

        mapping = _get_polars_mapping(from_col, to_col)

        result = (
            split_df
            .join(mapping, on="date", how="left")
            .with_columns(
                final_res=pl.when(
                    pl.col("converted").is_not_null() & 
                    pl.col("time").is_not_null() & 
                    (pl.col("time") != "")
                )
                .then(pl.col("converted") + " " + pl.col("time"))
                .otherwise(pl.col("converted"))
            )
            .get_column("final_res")
            .to_list()
        )
        return result

    else:
        source_series = pd.Series(values, dtype="object")
        split_df = source_series.str.split(" ", n=1, expand=True)
        date_only = split_df[0]
        time_only = split_df[1] if 1 in split_df.columns else pd.Series([None] * len(values))

        mapping = _get_pandas_mapping(from_col, to_col)
        
        merged = pd.DataFrame({"date": date_only}).merge(mapping, on="date", how="left")
        converted = merged["converted"]

        mask = converted.notna() & time_only.notna() & (time_only != "")
        result_series = converted.copy()
        result_series[mask] = converted[mask] + " " + time_only[mask]
        result_series[~converted.notna()] = None

        return result_series.tolist()
