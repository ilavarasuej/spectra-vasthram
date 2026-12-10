"""Integrity checks for the Vasthram dataset. Run with: pytest -q"""
import pandas as pd
import pytest

from spectra.config import L12_START, SCALE
from spectra.load import load_all


@pytest.fixture(scope="module")
def d():
    return load_all()


def test_row_counts(d):
    assert len(d["customers"]) == 40_000
    assert len(d["stores"]) == 30
    assert len(d["orders"]) > 100_000


def test_keys_are_unique_and_linked(d):
    assert d["customers"].customer_id.is_unique
    assert d["orders"].order_id.is_unique
    assert d["orders"].customer_id.isin(d["customers"].customer_id).all()
    assert d["order_items"].order_id.isin(d["orders"].order_id).all()
    assert d["order_items"].product_id.isin(d["products"].product_id).all()
    store_orders = d["orders"][d["orders"].channel == "Store"]
    assert store_orders.store_id.isin(d["stores"].store_id).all()


def test_scope_matches_proposal(d):
    c = d["customers"]
    assert set(c.state) == {"Tamil Nadu", "Karnataka", "Telangana", "Andhra Pradesh", "Kerala"}
    assert set(c.preferred_language) == {"Tamil", "Telugu", "Kannada", "Malayalam", "English"}
    assert list(c.age_group.cat.categories) == ["18-24", "25-34", "35-44", "45-54", "55+"]
    assert d["orders"].order_date.min() >= pd.Timestamp("2023-10-01")
    assert d["orders"].order_date.max() <= pd.Timestamp("2026-11-30")


def test_revenue_calibrated_to_153_crore(d):
    o = d["orders"]
    l12 = o[(o.order_status == "Completed") & (o.order_date >= L12_START)]
    revenue_cr = l12.net_value_inr.sum() * SCALE / 1e7
    assert 145 <= revenue_cr <= 160


def test_order_values_are_consistent(d):
    o = d["orders"]
    assert (o.net_value_inr <= o.gross_value_inr + 0.01).all()
    assert ((o.gross_value_inr - o.discount_inr - o.net_value_inr).abs() < 0.05).all()
    assert (o.n_items >= 1).all()
