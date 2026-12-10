"""Generate the synthetic Vasthram dataset (SPECTRA proposal v1.1).

A 40,000-customer sample of a South Indian fashion and lifestyle retailer with
30 physical stores and an online channel (app, website, WhatsApp), Oct 2023 - Nov 2026.
Multiply rupee totals and counts by 10 for the full ~4 lakh customer base (~Rs 153 crore a year).

Usage:
    python -m spectra.generate              # writes CSVs to data/
    python -m spectra.generate --out other/ # custom folder
The generator is seeded, so every run produces identical files.
"""
import argparse
import os

import numpy as np
import pandas as pd

from spectra.config import DATA_DIR, SEED

N_CUST = 40_000
START, END = pd.Timestamp("2023-10-01"), pd.Timestamp("2026-11-30")
LAMBDA_SCALE = 0.695  # purchase-rate calibration: last 12 months x 10 ~= Rs 153 crore


def main(out_dir: str = DATA_DIR, seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    OUT = out_dir
    os.makedirs(OUT, exist_ok=True)

    # ----------------------------------------------------------------- geography
    # city, state, tier, PIN prefix, customer weight, number of stores
    CITIES = [
        ("Chennai", "Tamil Nadu", 1, "600", 11.0, 3), ("Coimbatore", "Tamil Nadu", 2, "641", 5.0, 2),
        ("Madurai", "Tamil Nadu", 2, "625", 3.6, 1), ("Tiruchirappalli", "Tamil Nadu", 2, "620", 2.6, 1),
        ("Salem", "Tamil Nadu", 3, "636", 2.2, 1), ("Tirunelveli", "Tamil Nadu", 3, "627", 1.8, 1),
        ("Erode", "Tamil Nadu", 3, "638", 1.6, 0), ("Vellore", "Tamil Nadu", 3, "632", 1.4, 0),
        ("Bengaluru", "Karnataka", 1, "560", 13.0, 4), ("Mysuru", "Karnataka", 2, "570", 2.8, 1),
        ("Mangaluru", "Karnataka", 2, "575", 2.4, 1), ("Hubballi", "Karnataka", 3, "580", 2.0, 1),
        ("Belagavi", "Karnataka", 3, "590", 1.4, 0), ("Davanagere", "Karnataka", 3, "577", 1.0, 0),
        ("Hyderabad", "Telangana", 1, "500", 12.0, 4), ("Warangal", "Telangana", 3, "506", 2.2, 1),
        ("Karimnagar", "Telangana", 3, "505", 1.4, 0), ("Nizamabad", "Telangana", 3, "503", 1.2, 0),
        ("Visakhapatnam", "Andhra Pradesh", 2, "530", 4.4, 2), ("Vijayawada", "Andhra Pradesh", 2, "520", 4.0, 2),
        ("Tirupati", "Andhra Pradesh", 3, "517", 2.2, 1), ("Guntur", "Andhra Pradesh", 3, "522", 1.8, 0),
        ("Nellore", "Andhra Pradesh", 3, "524", 1.4, 0),
        ("Kochi", "Kerala", 2, "682", 4.4, 2), ("Thiruvananthapuram", "Kerala", 2, "695", 2.8, 1),
        ("Kozhikode", "Kerala", 3, "673", 2.0, 1), ("Thrissur", "Kerala", 3, "680", 1.6, 0),
        ("Kollam", "Kerala", 3, "691", 1.0, 0),
    ]
    city_df = pd.DataFrame(CITIES, columns=["city", "state", "city_tier", "pin_prefix", "weight", "n_stores"])
    assert city_df.n_stores.sum() == 30
    STATES = ["Tamil Nadu", "Karnataka", "Telangana", "Andhra Pradesh", "Kerala"]
    STATE_CODE = {"Tamil Nadu": "TN", "Karnataka": "KA", "Telangana": "TS", "Andhra Pradesh": "AP", "Kerala": "KL"}
    STATE_LANG = {"Tamil Nadu": "Tamil", "Karnataka": "Kannada", "Telangana": "Telugu", "Andhra Pradesh": "Telugu", "Kerala": "Malayalam"}

    # ----------------------------------------------------------------- stores
    AREAS = {
        "Chennai": ["T. Nagar", "Anna Nagar", "Velachery"], "Coimbatore": ["RS Puram", "Gandhipuram"],
        "Madurai": ["Town Hall Road"], "Tiruchirappalli": ["Thillai Nagar"], "Salem": ["Five Roads"], "Tirunelveli": ["Junction"],
        "Bengaluru": ["Jayanagar", "Malleshwaram", "Indiranagar", "Whitefield"], "Mysuru": ["Sayyaji Rao Road"],
        "Mangaluru": ["Hampankatta"], "Hubballi": ["Koppikar Road"],
        "Hyderabad": ["Ameerpet", "Kukatpally", "Dilsukhnagar", "Gachibowli"], "Warangal": ["Hanamkonda"],
        "Visakhapatnam": ["Dwaraka Nagar", "MVP Colony"], "Vijayawada": ["Benz Circle", "Governorpet"], "Tirupati": ["Tilak Road"],
        "Kochi": ["MG Road", "Edappally"], "Thiruvananthapuram": ["Pattom"], "Kozhikode": ["Mavoor Road"],
    }
    LATE_OPEN = {"Hubballi": "2025-03-15", "Tirupati": "2025-08-01", "Kozhikode": "2026-01-10", "Warangal": "2026-06-05"}
    stores = []
    sid = 1
    for _, c in city_df[city_df.n_stores > 0].iterrows():
        for k, area in enumerate(AREAS[c.city]):
            flagship = (k == 0 and c.city_tier == 1)
            fmt = "Flagship" if flagship else ("Standard" if c.city_tier <= 2 else "Express")
            size = {"Flagship": 9000, "Standard": 5000, "Express": 2800}[fmt] + int(rng.integers(-400, 400))
            opened = LATE_OPEN.get(c.city, str(pd.Timestamp("2016-01-01") + pd.Timedelta(days=int(rng.integers(0, 2400))))[:10])
            rent_per_sqft = {1: 210, 2: 130, 3: 85}[c.city_tier]
            stores.append(dict(store_id=f"ST{sid:02d}", store_name=f"Vasthram {area}", city=c.city, state=c.state,
                               city_tier=c.city_tier, store_format=fmt, size_sqft=size, opened_date=opened,
                               monthly_rent_inr=size * rent_per_sqft))
            sid += 1
    stores = pd.DataFrame(stores)

    # ----------------------------------------------------------------- products
    # category, gender, price low, price high, n products, item return rate online
    CATS = [
        ("Silk Sarees", "F", 3200, 16000, 30, 0.06), ("Cotton & Handloom Sarees", "F", 900, 4200, 24, 0.07),
        ("Kurtas & Ethnic Sets", "F", 700, 4500, 30, 0.12), ("Women's Western Wear", "F", 500, 3500, 30, 0.20),
        ("Blouses & Dupattas", "F", 300, 2200, 16, 0.08), ("Men's Ethnic Wear", "M", 600, 4800, 22, 0.08),
        ("Men's Shirts & T-shirts", "M", 400, 2800, 26, 0.13), ("Men's Trousers & Jeans", "M", 800, 3200, 18, 0.15),
        ("Kidswear", "U", 350, 2500, 22, 0.10), ("Footwear", "U", 450, 3800, 18, 0.16),
        ("Jewellery & Accessories", "U", 200, 4000, 20, 0.05), ("Home & Festive", "U", 150, 3500, 20, 0.04),
    ]
    CAT_NAMES = [c[0] for c in CATS]
    REGIONAL = {
        "Silk Sarees": [("Kanchipuram Silk Saree", "Tamil Nadu"), ("Mysore Silk Saree", "Karnataka"), ("Pochampally Ikat Silk Saree", "Telangana"),
                        ("Dharmavaram Silk Saree", "Andhra Pradesh"), ("Uppada Silk Saree", "Andhra Pradesh"), ("Kasavu Silk Saree", "Kerala"),
                        ("Gadwal Silk Saree", "Telangana"), ("Arani Silk Saree", "Tamil Nadu"), ("Banarasi-style Silk Saree", None), ("Soft Silk Saree", None)],
        "Cotton & Handloom Sarees": [("Chettinad Cotton Saree", "Tamil Nadu"), ("Ilkal Saree", "Karnataka"), ("Gadwal Cotton Saree", "Telangana"),
                                     ("Mangalagiri Cotton Saree", "Andhra Pradesh"), ("Kerala Kasavu Saree", "Kerala"), ("Venkatagiri Saree", "Andhra Pradesh"),
                                     ("Coimbatore Cotton Saree", "Tamil Nadu"), ("Printed Cotton Saree", None)],
        "Men's Ethnic Wear": [("Veshti with Angavastram", "Tamil Nadu"), ("Kasavu Mundu", "Kerala"), ("Panche Set", "Karnataka"), ("Pancha Kanduva Set", "Andhra Pradesh"),
                              ("Silk Kurta", None), ("Cotton Kurta Pyjama", None), ("Nehru Jacket", None), ("Silk Veshti", "Tamil Nadu")],
        "Home & Festive": [("Brass Pooja Thali Set", None), ("Clay Diya Set", None), ("Kolam Stencil & Rangoli Set", "Tamil Nadu"), ("Camphor & Agarbatti Combo", None),
                           ("Nilavilakku Brass Lamp", "Kerala"), ("Cotton Bedsheet Set", None), ("Festive Torans", None), ("Onam Pookalam Kit", "Kerala")],
    }
    GENERIC = {
        "Kurtas & Ethnic Sets": ["Anarkali Kurta Set", "Straight Kurta", "Salwar Suit Set", "Palazzo Kurta Set", "Chikankari Kurta", "Half Saree Set", "Pattu Pavadai"],
        "Women's Western Wear": ["Floral Midi Dress", "Linen Top", "High-rise Jeans", "Co-ord Set", "Wrap Dress", "Shirt Dress", "Crop Top", "Wide-leg Trousers"],
        "Blouses & Dupattas": ["Readymade Silk Blouse", "Embroidered Blouse", "Cotton Dupatta", "Silk Dupatta", "Leggings"],
        "Men's Shirts & T-shirts": ["Linen Shirt", "Oxford Shirt", "Polo T-shirt", "Printed Shirt", "Crew T-shirt", "Formal Shirt"],
        "Men's Trousers & Jeans": ["Slim Jeans", "Chinos", "Formal Trousers", "Cargo Trousers"],
        "Kidswear": ["Kids Pattu Pavadai", "Boys Kurta Set", "Kids Party Dress", "Kids T-shirt Pack", "Kids Dhoti Set", "School Shoes"],
        "Footwear": ["Kolhapuri Sandals", "Juttis", "Sneakers", "Formal Shoes", "Heels", "Flip-flops"],
        "Jewellery & Accessories": ["Temple Jewellery Set", "Oxidised Earrings", "Bangles Set", "Handbag", "Watch", "Leather Belt", "Hair Accessories"],
    }
    products = []
    pid = 1
    for cat, g, lo, hi, n, rr in CATS:
        names = REGIONAL.get(cat, [(x, None) for x in GENERIC.get(cat, [cat])])
        prices = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        for i in range(n):
            base, home_state = names[i % len(names)]
            variant = ["Classic", "Premium", "Festive", "Everyday", "Designer", "Heritage", "Lite"][(i // len(names)) % 7]
            products.append(dict(product_id=f"P{pid:04d}", product_name=f"{base} - {variant}", category=cat, gender_target=g,
                                 regional_state=home_state or "All", mrp_inr=int(round(prices[i], -1)),
                                 cost_inr=int(round(prices[i] * rng.uniform(0.48, 0.6), -1)), return_rate_online=rr))
            pid += 1
    products = pd.DataFrame(products)
    prod_by_cat = {}
    for c in CAT_NAMES:
        pdf = products[products.category == c].sort_values("mrp_inr")
        prod_by_cat[c] = (pdf.product_id.values, pdf.mrp_inr.values, pdf.cost_inr.values, pdf.regional_state.values)
    CAT_RR = dict(zip([c[0] for c in CATS], [c[5] for c in CATS]))

    # ----------------------------------------------------------------- customers
    AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55+"]
    AGE_P = [0.17, 0.33, 0.26, 0.15, 0.09]
    AGE_RANGE = {"18-24": (18, 24), "25-34": (25, 34), "35-44": (35, 44), "45-54": (45, 54), "55+": (55, 74)}
    FIRST = {
        "Tamil Nadu": (["Priya", "Lakshmi", "Divya", "Kavya", "Meena", "Anitha", "Revathi", "Saranya", "Gayathri", "Nithya", "Deepa", "Janani"],
                       ["Karthik", "Arun", "Vignesh", "Suresh", "Senthil", "Prakash", "Rajesh", "Balaji", "Murugan", "Ashwin", "Dinesh", "Ganesh"]),
        "Karnataka": (["Ananya", "Shruti", "Pooja", "Kavitha", "Rashmi", "Sowmya", "Bhavya", "Deepika", "Pallavi", "Harini", "Spoorthi", "Nayana"],
                      ["Rahul", "Kiran", "Manjunath", "Prashanth", "Naveen", "Santosh", "Vinay", "Raghav", "Sudeep", "Harsha", "Shreyas", "Darshan"]),
        "Telangana": (["Sravani", "Swathi", "Keerthi", "Madhavi", "Sirisha", "Bhargavi", "Lavanya", "Haritha", "Tejaswini", "Mounika", "Pranathi", "Sahithi"],
                      ["Srinivas", "Venkatesh", "Ravi", "Sai Kiran", "Naresh", "Mahesh", "Krishna", "Vamshi", "Anil", "Pavan", "Rohith", "Abhinav"]),
        "Andhra Pradesh": (["Sravya", "Lalitha", "Padma", "Sunitha", "Durga", "Hema", "Bhavani", "Sindhu", "Aparna", "Vyshnavi", "Likitha", "Gowthami"],
                           ["Ramesh", "Satish", "Chaitanya", "Gopi", "Srikanth", "Phani", "Ravi Teja", "Siva", "Kalyan", "Harish", "Ajay", "Bhanu"]),
        "Kerala": (["Anjali", "Aiswarya", "Gopika", "Athira", "Reshma", "Neethu", "Arya", "Sreelakshmi", "Meera", "Parvathy", "Amala", "Fathima"],
                   ["Arjun", "Vishnu", "Rahul", "Akhil", "Sreejith", "Midhun", "Jithin", "Nikhil", "Abhilash", "Anoop", "Joseph", "Faisal"]),
    }
    LAST = {"Tamil Nadu": ["Kumar", "Raman", "Subramanian", "Natarajan", "Pandian", "Selvam", "Krishnan", "Iyer"],
            "Karnataka": ["Gowda", "Rao", "Shetty", "Hegde", "Kulkarni", "Bhat", "Naik", "Murthy"],
            "Telangana": ["Reddy", "Rao", "Goud", "Yadav", "Chary", "Varma", "Naidu", "Kumar"],
            "Andhra Pradesh": ["Naidu", "Reddy", "Chowdary", "Raju", "Sastry", "Prasad", "Varma", "Rao"],
            "Kerala": ["Nair", "Menon", "Pillai", "Kurian", "Thomas", "Varghese", "Panicker", "Nambiar"]}

    cw = city_df.weight / city_df.weight.sum()
    ci = rng.choice(len(city_df), N_CUST, p=cw)
    cust = city_df.iloc[ci][["city", "state", "city_tier", "pin_prefix", "n_stores"]].reset_index(drop=True)
    cust.insert(0, "customer_id", [f"C{i:06d}" for i in range(1, N_CUST + 1)])
    cust["gender"] = np.where(rng.random(N_CUST) < 0.58, "F", "M")
    cust["age_group"] = rng.choice(AGE_GROUPS, N_CUST, p=AGE_P)
    lo_hi = np.array([AGE_RANGE[a] for a in cust.age_group])
    cust["age"] = rng.integers(lo_hi[:, 0], lo_hi[:, 1] + 1)
    cust["first_name"] = [rng.choice(FIRST[s][0 if g == "F" else 1]) for s, g in zip(cust.state, cust.gender)]
    cust["last_name"] = [rng.choice(LAST[s]) for s in cust.state]
    cust["pin_code"] = [p + f"{int(rng.integers(1, 99)):03d}" for p in cust.pin_prefix]
    # five languages: Tamil, Kannada, Telugu, Malayalam, English
    p_eng = np.select([cust.city_tier == 1, cust.city_tier == 2], [0.42, 0.27], 0.15) + np.where(cust.age_group.isin(["18-24", "25-34"]), 0.08, -0.05)
    cust["preferred_language"] = np.where(rng.random(N_CUST) < p_eng, "English", cust.state.map(STATE_LANG))
    # home store
    store_city = stores.groupby("city").store_id.apply(list).to_dict()
    cust["home_store_id"] = [rng.choice(store_city[c]) if c in store_city else "" for c in cust.city]
    # sign-up dates: 55% existing before Oct 2023, rest joined during the period (growing)
    existing = rng.random(N_CUST) < 0.62
    d_exist = pd.Timestamp("2019-01-01") + pd.to_timedelta(rng.integers(0, (START - pd.Timestamp("2019-01-01")).days, N_CUST), unit="D")
    span = (END - START).days
    d_new = START + pd.to_timedelta((span * rng.random(N_CUST) ** 0.85 * 0.98).astype(int), unit="D")  # slightly more joins later
    cust["signup_date"] = np.where(existing, d_exist, d_new)
    cust["signup_date"] = pd.to_datetime(cust.signup_date)
    age_young = cust.age_group.isin(["18-24", "25-34"]).values
    cust["acquisition_channel"] = np.where(cust.home_store_id != "",
        rng.choice(["Store walk-in", "Instagram", "Google search", "Referral", "WhatsApp"], N_CUST, p=[0.55, 0.15, 0.12, 0.1, 0.08]),
        rng.choice(["Instagram", "Google search", "Referral", "WhatsApp", "Marketplace"], N_CUST, p=[0.3, 0.27, 0.15, 0.13, 0.15]))
    cust.loc[~age_young & (cust.acquisition_channel == "Instagram"), "acquisition_channel"] = "Referral"
    cust["loyalty_member"] = rng.random(N_CUST) < np.where(cust.home_store_id != "", 0.48, 0.28)
    cust["consent_whatsapp"] = rng.random(N_CUST) < 0.74
    cust["consent_sms"] = rng.random(N_CUST) < 0.81
    cust["consent_email"] = rng.random(N_CUST) < np.where(age_young, 0.66, 0.5)
    cust["consent_push"] = rng.random(N_CUST) < np.where(age_young, 0.52, 0.25)

    # latent behaviour
    AGE_IDX = {a: i for i, a in enumerate(AGE_GROUPS)}
    ai = cust.age_group.map(AGE_IDX).values
    lam_age = np.array([2.3, 2.6, 2.4, 1.9, 1.5])[ai]
    lam_tier = np.select([cust.city_tier == 1, cust.city_tier == 2], [1.12, 1.0], 0.86)
    lam = rng.gamma(1.6, 1 / 1.6, N_CUST) * lam_age * lam_tier * LAMBDA_SCALE
    never = rng.random(N_CUST) < 0.13
    lam[never] = 0
    hazard = rng.beta(1.2, 70, N_CUST) * np.array([1.35, 1.1, 0.9, 0.75, 0.65])[ai]  # monthly dropout
    price_pct = np.clip(rng.beta(2.2, 2.6, N_CUST) + np.array([-0.16, -0.03, 0.06, 0.1, 0.13])[ai]
                        + np.select([cust.city_tier == 1, cust.city_tier == 2], [0.07, 0.0], -0.07), 0.02, 0.98)
    pre_years = np.clip((START - cust.signup_date).dt.days.values / 365.25, 0, None)
    cust["orders_before_oct2023"] = rng.poisson(lam * pre_years * 0.8)
    # probability an order is online (rises over time, see below)
    has_store = (cust.home_store_id != "").values
    p_online0 = np.where(has_store, np.array([0.62, 0.45, 0.3, 0.2, 0.12])[ai], np.array([0.97, 0.95, 0.93, 0.9, 0.86])[ai])
    disc_sens = np.clip(rng.beta(2, 3, N_CUST) + np.array([0.18, 0.08, 0.0, -0.05, -0.1])[ai], 0, 1)
    fest_sens = np.clip(rng.beta(2, 2, N_CUST) + np.array([-0.1, 0.0, 0.08, 0.12, 0.15])[ai], 0.05, 1)

    # category affinity: base by gender x age, boosted by state for regional ethnic
    def affinity(g, a, state):
        w = dict.fromkeys(CAT_NAMES, 0.0)
        if g == "F":
            w.update({"Silk Sarees": [0.02, 0.06, 0.12, 0.18, 0.22][a], "Cotton & Handloom Sarees": [0.03, 0.06, 0.1, 0.14, 0.18][a],
                      "Kurtas & Ethnic Sets": [0.18, 0.2, 0.16, 0.12, 0.08][a], "Women's Western Wear": [0.32, 0.22, 0.1, 0.04, 0.01][a],
                      "Blouses & Dupattas": [0.04, 0.06, 0.07, 0.08, 0.08][a], "Men's Ethnic Wear": [0.01, 0.03, 0.05, 0.05, 0.05][a],
                      "Men's Shirts & T-shirts": [0.02, 0.03, 0.04, 0.03, 0.02][a], "Kidswear": [0.0, 0.08, 0.12, 0.05, 0.06][a],
                      "Footwear": [0.14, 0.09, 0.06, 0.05, 0.03][a], "Jewellery & Accessories": [0.16, 0.1, 0.08, 0.08, 0.07][a],
                      "Home & Festive": [0.02, 0.04, 0.08, 0.14, 0.18][a]})
        else:
            w.update({"Men's Ethnic Wear": [0.06, 0.08, 0.12, 0.18, 0.24][a], "Men's Shirts & T-shirts": [0.34, 0.3, 0.24, 0.2, 0.16][a],
                      "Men's Trousers & Jeans": [0.24, 0.2, 0.16, 0.13, 0.1][a], "Footwear": [0.18, 0.12, 0.08, 0.07, 0.06][a],
                      "Kidswear": [0.0, 0.06, 0.12, 0.05, 0.04][a], "Silk Sarees": [0.0, 0.04, 0.07, 0.1, 0.12][a],
                      "Jewellery & Accessories": [0.12, 0.08, 0.06, 0.05, 0.04][a], "Home & Festive": [0.02, 0.04, 0.07, 0.11, 0.14][a],
                      "Kurtas & Ethnic Sets": [0.02, 0.03, 0.04, 0.03, 0.02][a]})
        v = np.array([w[c] for c in CAT_NAMES]) + 0.003
        return v / v.sum()
    AFF = {(g, a): affinity(g, a, None) for g in "FM" for a in range(5)}

    # ----------------------------------------------------------------- seasonality
    FESTIVALS = {  # (name, date, states, month multiplier)
        "Pongal": [("2024-01-15", ["Tamil Nadu"], 1.55), ("2025-01-14", ["Tamil Nadu"], 1.55), ("2026-01-14", ["Tamil Nadu"], 1.55)],
        "Sankranti": [("2024-01-15", ["Andhra Pradesh", "Telangana", "Karnataka"], 1.35), ("2025-01-14", ["Andhra Pradesh", "Telangana", "Karnataka"], 1.35),
                      ("2026-01-14", ["Andhra Pradesh", "Telangana", "Karnataka"], 1.35)],
        "Ugadi": [("2024-04-09", ["Karnataka", "Telangana", "Andhra Pradesh"], 1.4), ("2025-03-30", ["Karnataka", "Telangana", "Andhra Pradesh"], 1.4),
                  ("2026-03-19", ["Karnataka", "Telangana", "Andhra Pradesh"], 1.4)],
        "Tamil New Year": [("2024-04-14", ["Tamil Nadu"], 1.2), ("2025-04-14", ["Tamil Nadu"], 1.2), ("2026-04-14", ["Tamil Nadu"], 1.2)],
        "Vishu": [("2024-04-14", ["Kerala"], 1.3), ("2025-04-14", ["Kerala"], 1.3), ("2026-04-15", ["Kerala"], 1.3)],
        "Onam": [("2024-09-15", ["Kerala"], 1.85), ("2025-09-05", ["Kerala"], 1.85), ("2026-08-26", ["Kerala"], 1.85)],
        "Dasara": [("2023-10-24", ["Karnataka", "Telangana"], 1.3), ("2024-10-12", ["Karnataka", "Telangana"], 1.3), ("2025-10-02", ["Karnataka", "Telangana"], 1.3),
                   ("2026-10-20", ["Karnataka", "Telangana"], 1.3)],
        "Diwali": [("2023-11-12", STATES, 1.5), ("2024-11-01", STATES, 1.5), ("2025-10-20", STATES, 1.5), ("2026-11-08", STATES, 1.5)],
        "Christmas": [("2023-12-25", ["Kerala"], 1.4), ("2024-12-25", ["Kerala"], 1.4), ("2025-12-25", ["Kerala"], 1.4)],
    }
    fest_rows = []
    for name, lst in FESTIVALS.items():
        for d, sts, m in lst:
            for s in sts:
                mult = m if not (name == "Diwali" and s == "Kerala") else 1.15
                fest_rows.append(dict(festival=name, date=pd.Timestamp(d), state=s, multiplier=mult))
    fest = pd.DataFrame(fest_rows)
    BASE_MONTH = {1: 1.0, 2: 0.78, 3: 0.84, 4: 0.92, 5: 1.02, 6: 0.8, 7: 0.95, 8: 0.9, 9: 0.95, 10: 1.08, 11: 1.12, 12: 1.05}
    months = pd.period_range(START, END, freq="M")
    EOSS = {1: (1, 20), 7: (1, 25)}  # end-of-season sale windows

    def month_mult(state, per):
        m = BASE_MONTH[per.month]
        f = fest[(fest.state == state) & (fest.date.dt.to_period("M") == per)]
        for _, r in f.iterrows():
            m *= r.multiplier
        # festival in the first week of next month pulls demand forward
        nxt = fest[(fest.state == state) & (fest.date.dt.to_period("M") == per + 1) & (fest.date.dt.day <= 7)]
        for _, r in nxt.iterrows():
            m *= 1 + (r.multiplier - 1) * 0.45
        return m
    MM = {(s, p): month_mult(s, p) for s in STATES for p in months}
    avg_mm = np.mean(list(MM.values()))
    MM = {k: v / avg_mm for k, v in MM.items()}

    # ----------------------------------------------------------------- orders
    store_open = dict(zip(stores.store_id, pd.to_datetime(stores.opened_date)))
    st_states = cust.state.values
    orders, items = [], []
    oid = 0
    alive = np.ones(N_CUST, bool)
    signup = cust.signup_date.values.astype("datetime64[D]")
    for per in months:
        m0 = per.start_time
        days_in = per.days_in_month
        years = (m0 - START).days / 365.25
        trend = 1.09 ** years
        # dropout this month for those signed up
        started = signup <= np.datetime64(per.end_time.date())
        alive &= ~((rng.random(N_CUST) < hazard) & started & (signup < np.datetime64(m0.date())))
        mult = np.array([MM[(s, per)] for s in STATES])
        smult = mult[pd.Categorical(st_states, categories=STATES).codes]
        fest_amp = 1 + (smult - 1) * (0.4 + fest_sens)  # festival-sensitive customers react more
        eoss_amp = 1 + (0.18 * disc_sens if per.month in EOSS else 0)
        rate = lam / 12 * np.maximum(fest_amp, 0.3) * eoss_amp * trend
        frac = np.ones(N_CUST)
        new_this = (signup >= np.datetime64(m0.date())) & (signup <= np.datetime64(per.end_time.date()))
        frac[new_this] = (np.datetime64(per.end_time.date()) - signup[new_this]).astype(int) / days_in
        rate = np.where(started & alive, rate * frac, 0)
        k = rng.poisson(rate)
        # first-order boost for brand-new customers
        k[new_this & (lam > 0)] = np.maximum(k[new_this & (lam > 0)], (rng.random((new_this & (lam > 0)).sum()) < 0.55).astype(int))
        idx = np.repeat(np.arange(N_CUST), k)
        if len(idx) == 0:
            continue
        # day of month: pull toward festival dates for that state
        day = rng.integers(1, days_in + 1, len(idx))
        fmonth = fest[fest.date.dt.to_period("M") == per]
        for s in STATES:
            fd = fmonth[fmonth.state == s]
            if len(fd):
                sel = (st_states[idx] == s) & (rng.random(len(idx)) < 0.55)
                fday = fd.iloc[0].date.day
                day[sel] = np.clip(fday - rng.integers(0, 13, sel.sum()), 1, days_in)
        if per.month in EOSS:
            a, b = EOSS[per.month]
            sel = rng.random(len(idx)) < 0.5
            day[sel] = rng.integers(a, b + 1, sel.sum())
        dates = pd.to_datetime([f"{per.year}-{per.month:02d}-{d:02d}" for d in day])
        # keep orders after signup
        ok = dates.values.astype("datetime64[D]") >= signup[idx]
        idx, dates = idx[ok], dates[ok]
        n = len(idx)
        # channel
        p_on = np.clip(p_online0[idx] + 0.055 * years, 0, 0.99)
        online = rng.random(n) < p_on
        hs = cust.home_store_id.values[idx]
        closed = np.array([h != "" and store_open[h] > d for h, d in zip(hs, dates)])
        online |= (hs == "") | closed
        a_i = ai[idx]
        sub = np.where(online, np.select([a_i <= 1, a_i == 2], [rng.choice(["App", "Website", "WhatsApp"], n, p=[0.6, 0.3, 0.1]),
                                                               rng.choice(["App", "Website", "WhatsApp"], n, p=[0.4, 0.35, 0.25])],
                                         rng.choice(["App", "Website", "WhatsApp"], n, p=[0.2, 0.35, 0.45])), "Store")
        is_fest = np.array([MM[(s, per)] > 1.2 for s in st_states[idx]])
        hour = np.where(online, rng.choice(np.arange(24), n, p=(lambda a: a / a.sum())(np.array([2, 1, .5, .3, .3, .5, 1, 2, 3, 4, 5, 6, 7, 6, 5, 5, 5, 6, 7, 8, 9, 10, 9, 5]))),
                        rng.choice(np.arange(10, 22), n, p=(lambda a: a / a.sum())(np.array([4, 6, 7, 7, 6, 6, 7, 9, 12, 14, 13, 9.]))))
        # payment
        pay = np.where(online,
                       np.where(rng.random(n) < np.where((a_i >= 3) | (cust.city_tier.values[idx] == 3), 0.32, 0.12), "COD",
                                rng.choice(["UPI", "Card", "Wallet/BNPL"], n, p=[0.68, 0.22, 0.10])),
                       np.where(rng.random(n) < np.where(a_i >= 4, 0.3, 0.1), "Cash", rng.choice(["UPI", "Card"], n, p=[0.62, 0.38])))
        for j in range(n):
            c = idx[j]
            oid += 1
            g = cust.gender.values[c]
            aff = AFF[(g, a_i[j])].copy()
            stt = st_states[c]
            if is_fest[j]:
                for cc in ["Silk Sarees", "Men's Ethnic Wear", "Home & Festive", "Kidswear", "Jewellery & Accessories", "Cotton & Handloom Sarees"]:
                    aff[CAT_NAMES.index(cc)] *= 1.7
            if per.month in EOSS:
                for cc in ["Women's Western Wear", "Men's Shirts & T-shirts", "Men's Trousers & Jeans", "Footwear"]:
                    aff[CAT_NAMES.index(cc)] *= 1.6
            if stt == "Kerala" and per.month in (8, 9):
                aff[CAT_NAMES.index("Cotton & Handloom Sarees")] *= 2.2; aff[CAT_NAMES.index("Men's Ethnic Wear")] *= 2.0
            aff /= aff.sum()
            n_items = 1 + min(rng.poisson(0.5 + 0.35 * (not online[j]) + 0.35 * is_fest[j] + 0.15 * (a_i[j] >= 2)), 5)
            cats = [rng.choice(CAT_NAMES, p=aff)]
            COMP = {"Silk Sarees": ["Blouses & Dupattas", "Jewellery & Accessories", "Home & Festive"],
                    "Cotton & Handloom Sarees": ["Blouses & Dupattas", "Jewellery & Accessories"],
                    "Kurtas & Ethnic Sets": ["Blouses & Dupattas", "Footwear", "Jewellery & Accessories"],
                    "Women's Western Wear": ["Footwear", "Jewellery & Accessories", "Women's Western Wear"],
                    "Men's Ethnic Wear": ["Kidswear", "Footwear", "Men's Ethnic Wear"],
                    "Men's Shirts & T-shirts": ["Men's Trousers & Jeans", "Men's Shirts & T-shirts"],
                    "Men's Trousers & Jeans": ["Men's Shirts & T-shirts"], "Kidswear": ["Kidswear", "Footwear"],
                    "Home & Festive": ["Home & Festive"], "Footwear": ["Women's Western Wear", "Men's Shirts & T-shirts"],
                    "Jewellery & Accessories": ["Kurtas & Ethnic Sets", "Silk Sarees"], "Blouses & Dupattas": ["Kurtas & Ethnic Sets"]}
            for _ in range(n_items - 1):
                if rng.random() < 0.55:
                    cats.append(rng.choice(COMP[cats[0]]))
                else:
                    cats.append(rng.choice(CAT_NAMES, p=aff))
            gross = disc = 0.0
            d = dates[j]
            for cat in cats:
                ids, mrps, costs, regs = prod_by_cat[cat]
                q = np.clip(price_pct[c] + rng.normal(0, 0.15), 0, 0.999)
                pos = int(q * len(ids))
                lo_, hi_ = max(0, pos - 3), min(len(ids), pos + 4)
                reg = [t for t in range(lo_, hi_) if regs[t] == stt]
                t = reg[0] if (reg and rng.random() < 0.6) else int(rng.integers(lo_, hi_))
                p_id, p_mrp, p_cost = ids[t], mrps[t], costs[t]
                qty = 1 if cat not in ("Kidswear", "Home & Festive", "Blouses & Dupattas") else int(rng.choice([1, 1, 2, 3]))
                dp = 0.0
                if per.month in EOSS and EOSS[per.month][0] <= d.day <= EOSS[per.month][1] and cat in ("Women's Western Wear", "Men's Shirts & T-shirts", "Men's Trousers & Jeans", "Footwear", "Kurtas & Ethnic Sets"):
                    dp = rng.choice([0.2, 0.3, 0.4])
                elif is_fest[j]:
                    dp = rng.choice([0.0, 0.1, 0.15], p=[0.45, 0.35, 0.2])
                if rng.random() < disc_sens[c] * (0.35 if online[j] else 0.12):
                    dp = max(dp, 0.1)
                line = p_mrp * qty
                gross += line; disc += line * dp
                items.append((oid, p_id, cat, qty, int(p_mrp), round(dp, 2), round(line * (1 - dp), 2), int(p_cost * qty)))
            rr = 0.02 + 0.6 * max(CAT_RR[x] for x in cats) if online[j] else 0.02
            status = "Completed"
            u = rng.random()
            if online[j] and u < 0.035:
                status = "Cancelled"
            elif u < rr:
                status = "Returned"
            orders.append((oid, cust.customer_id.values[c], d.date(), int(hour[j]), "Online" if online[j] else "Store", sub[j],
                           "" if online[j] else hs[j], stt, cust.city.values[c], pay[j], n_items, round(gross, 2), round(disc, 2),
                           round(gross - disc, 2), status, bool(is_fest[j])))

    orders = pd.DataFrame(orders, columns=["order_id", "customer_id", "order_date", "order_hour", "channel", "sub_channel", "store_id", "state",
                                           "city", "payment_mode", "n_items", "gross_value_inr", "discount_inr", "net_value_inr", "order_status",
                                           "festival_window"])
    orders["order_id"] = orders.order_id.map(lambda i: f"O{i:07d}")
    items = pd.DataFrame(items, columns=["order_id", "product_id", "category", "quantity", "mrp_inr", "discount_pct", "line_net_inr", "line_cost_inr"])
    items["order_id"] = items.order_id.map(lambda i: f"O{i:07d}")

    # ----------------------------------------------------------------- inventory (store x category x month)
    # Reactive policy: stock for a month = units sold in the same month last year x 1.05
    # (or the trailing 3-month average when there is no history). Festivals that move
    # month to month (Diwali, Onam, Ugadi) therefore create stock-outs and excess.
    oi = items.merge(orders[["order_id", "order_date", "store_id", "order_status"]], on="order_id")
    oi = oi[(oi.store_id != "") & (oi.order_status != "Cancelled")]
    oi["month"] = pd.to_datetime(oi.order_date).dt.to_period("M")
    dem = oi.groupby(["store_id", "category", "month"]).quantity.sum()
    inv = []
    for s in stores.store_id:
        for cat in CAT_NAMES:
            series = dem.get((s, cat), pd.Series(dtype=float)) if (s, cat) in dem.index.droplevel(2) else pd.Series(dtype=float)
            hist = {}
            for per in months:
                if store_open[s] > per.end_time:
                    continue
                demand = int(series.get(per, 0)) if len(series) else 0
                ly = hist.get(per - 12)
                trail = [hist[p] for p in (per - 1, per - 2, per - 3) if p in hist]
                base = ly if ly is not None else (np.mean(trail) if trail else demand * rng.uniform(0.8, 1.2))
                planned = int(max(2, round(base * 1.22 + 1 + rng.normal(0, 1))))
                rop = int(max(1, round(planned * 0.3)))
                short = max(0, demand - planned)
                short = short if short > 0.1 * demand else 0
                so_days = int(min(days_in_month := per.days_in_month, round(days_in_month * short / max(demand, 1) * 1.4))) if short else 0
                inv.append((per.strftime("%Y-%m"), s, cat, planned, rop, demand, short, so_days, max(0, planned - demand)))
                hist[per] = demand
    inventory = pd.DataFrame(inv, columns=["month", "store_id", "category", "planned_stock_units", "reorder_point_units", "demand_units",
                                           "short_units", "stockout_days", "excess_units"])

    # ----------------------------------------------------------------- write
    cust_out = cust.drop(columns=["pin_prefix", "n_stores"])
    cust_out["signup_date"] = cust_out.signup_date.dt.date
    cust_out = cust_out[["customer_id", "first_name", "last_name", "gender", "age", "age_group", "state", "city", "city_tier", "pin_code",
                         "preferred_language", "home_store_id", "signup_date", "orders_before_oct2023", "acquisition_channel", "loyalty_member",
                         "consent_whatsapp", "consent_sms", "consent_email", "consent_push"]]
    cust_out.to_csv(os.path.join(OUT, "customers.csv"), index=False)
    stores.to_csv(os.path.join(OUT, "stores.csv"), index=False)
    products.to_csv(os.path.join(OUT, "products.csv"), index=False)
    orders.to_csv(os.path.join(OUT, "orders.csv"), index=False)
    items.to_csv(os.path.join(OUT, "order_items.csv"), index=False)
    inventory.to_csv(os.path.join(OUT, "inventory_monthly.csv"), index=False)
    fest.assign(date=fest.date.dt.date).to_csv(os.path.join(OUT, "festival_calendar.csv"), index=False)

    valid = orders[orders.order_status == "Completed"]
    last12 = valid[pd.to_datetime(valid.order_date) >= "2025-12-01"]
    print(f"customers {len(cust_out):,}  orders {len(orders):,}  items {len(items):,}  inventory rows {len(inventory):,}")
    print(f"last-12-month net revenue (sample) Rs {last12.net_value_inr.sum()/1e7:.2f} cr  -> x10 = Rs {last12.net_value_inr.sum()*10/1e7:.1f} cr")


def cli() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=DATA_DIR, help="output folder for the CSV files (default: data/)")
    p.add_argument("--seed", type=int, default=SEED, help="random seed (default: %(default)s)")
    a = p.parse_args()
    main(a.out, a.seed)


if __name__ == "__main__":
    cli()
