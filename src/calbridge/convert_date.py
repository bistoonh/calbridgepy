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
    raw_input = [dates] if is_scalar else list(dates)
    values = normalize_date(raw_input)

    if not values:
        return []

    calendar_map = _get_calendar_map()

    if pl is not None:
        # --- Fully Vectorized Polars Implementation (Zero Python Loops) ---
        
        # 1. Create a DataFrame for the normalized input strings
        df_input = pl.DataFrame({"original": values}, schema={"original": pl.Utf8})
        
        # 2. Split into date and time parts using vectorized string operations
        split_df = df_input.with_columns(
            date=pl.col("original").str.splitn(" ", 2).struct.field("field_0"),
            time=pl.col("original").str.splitn(" ", 2).struct.field("field_1"),
        )
        
        # 3. Prepare unique mapping table from calendar map
        mapping = calendar_map.select(
            pl.col(from_col).alias("date"),
            pl.col(to_col).alias("converted"),
        ).unique(subset="date", keep="first", maintain_order=True)
        
        # 4. Perform left join and compute final result column directly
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

    else:
        # --- Pandas / Fallback Vectorized/Optimized Implementation ---
        source_series = pd.Series(values)
        split_df = source_series.str.split(" ", n=1, expand=True)
        date_only = split_df[0]
        time_only = split_df[1] if 1 in split_df.columns else pd.Series([None] * len(values))

        mapping = (
            calendar_map[[from_col, to_col]]
            .rename(columns={from_col: 0, to_col: "converted"})
            .drop_duplicates(subset=0, keep="first")
        )
        
        merged = pd.DataFrame({0: date_only}).merge(mapping, on=0, how="left")
        converted = merged["converted"]

        # Recombine using pandas vectorized conditions
        mask = converted.notna() & time_only.notna() & (time_only != "")
        result_series = converted.copy()
        result_series[mask] = converted[mask] + " " + time_only[mask]
        result_series[~converted.notna()] = None
        
        result = result_series.tolist()

    return result[0] if is_scalar else result
