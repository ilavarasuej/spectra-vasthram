"""Project paths and shared constants."""
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(ROOT, "data")
DASHBOARD_DIR = os.path.join(ROOT, "dashboard")

SEED = 2026
SCALE = 10  # the data is a 40,000-customer sample; x10 = full ~4 lakh customer base
L12_START = "2025-12-01"  # "last 12 months" = Dec 2025 - Nov 2026
P12_START = "2024-12-01"
AGE_ORDER = ["18-24", "25-34", "35-44", "45-54", "55+"]
STATES = ["Tamil Nadu", "Karnataka", "Telangana", "Andhra Pradesh", "Kerala"]
