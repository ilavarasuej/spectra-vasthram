"""Load the Vasthram CSVs with the right types."""
import os

import pandas as pd

from spectra.config import AGE_ORDER, DATA_DIR


def load_all(data_dir: str = DATA_DIR) -> dict:
    """Return a dict of DataFrames: customers, stores, products, orders, order_items, inventory, festivals."""
    p = lambda f: os.path.join(data_dir, f)
    customers = pd.read_csv(p("customers.csv"), parse_dates=["signup_date"])
    customers["age_group"] = pd.Categorical(customers.age_group, AGE_ORDER, ordered=True)
    return {
        "customers": customers,
        "stores": pd.read_csv(p("stores.csv"), parse_dates=["opened_date"]),
        "products": pd.read_csv(p("products.csv")),
        "orders": pd.read_csv(p("orders.csv"), parse_dates=["order_date"]),
        "order_items": pd.read_csv(p("order_items.csv")),
        "inventory": pd.read_csv(p("inventory_monthly.csv")),
        "festivals": pd.read_csv(p("festival_calendar.csv"), parse_dates=["date"]),
    }
