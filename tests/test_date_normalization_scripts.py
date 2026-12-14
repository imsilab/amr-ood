"""Tests for dataset date recovery helpers used by the fetch scripts."""

import pandas as pd


def test_bvbrc_normalize_collection_fields_swaps_day_month_and_falls_back_to_year():
    from scripts.fetch_bvbrc_collection_dates import normalize_collection_fields

    fixed_date, fixed_source = normalize_collection_fields("2006-20-01", pd.NA)
    fallback_date, fallback_source = normalize_collection_fields("missing", 2018)

    assert fixed_date == "2006-01-20"
    assert fixed_source == "bvbrc_api_collection_date"
    assert fallback_date == "2018-01-01"
    assert fallback_source == "bvbrc_api_collection_year"


def test_ncbi_fetch_normalize_collection_date_rejects_ranges_and_placeholders():
    from scripts.fetch_ncbi_collection_dates import normalize_collection_date

    assert pd.isna(normalize_collection_date("missing"))
    assert pd.isna(normalize_collection_date("2016/2017"))
    assert pd.isna(normalize_collection_date("2012-01/2017-12"))
    assert normalize_collection_date("2020/07") == "2020-07-01"
