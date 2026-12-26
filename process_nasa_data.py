import os
import glob
import numpy as np
import pandas as pd

print("--- Processing Official NASA Satellite CSV Files ---")
os.makedirs("data", exist_ok=True)

# Master lookup from uttarakhand_gps_points.csv to map clean District, City, Zone_Type
df_meta = pd.read_csv("uttarakhand_gps_points.csv")
meta_records = []
for row_id in df_meta["ID"]:
    dist, city, ztype = row_id.split("_")
    nasa_clean_id = row_id.replace("_", "").replace(" ", "")
    meta_records.append((nasa_clean_id, row_id, dist, city, ztype))
df_lookup = pd.DataFrame(meta_records, columns=["NASA_ID", "Clean_ID", "district", "city", "zone_type"])

# 1. Load the 3 NASA CSV files dynamically
lst_file = glob.glob("raw_nasa/*MOD11A2*results.csv")[0]
veg_file = glob.glob("raw_nasa/*MOD13Q1*results.csv")[0]
dem_file = glob.glob("raw_nasa/*SRTMGL1*results.csv")[0]

df_lst = pd.read_csv(lst_file)
df_veg = pd.read_csv(veg_file)
df_dem = pd.read_csv(dem_file)

# Normalize IDs across all NASA files
for d in [df_lst, df_veg, df_dem]:
    d["NASA_ID"] = d["ID"].astype(str).str.replace("_", "").str.replace(" ", "")

# 2. Extract Elevation (Static per location ID)
dem_col = [c for c in df_dem.columns if "SRTMGL1_DEM" in c][0]
df_dem_clean = df_dem[["NASA_ID", dem_col]].drop_duplicates(subset=["NASA_ID"]).rename(columns={dem_col: "elevation"})

# 3. Clean Land Surface Temperature (MOD11A2)
lst_col = [c for c in df_lst.columns if "LST_Day_1km" in c and "QC" not in c][0]
df_lst_clean = df_lst[["NASA_ID", "Latitude", "Longitude", "Date", lst_col]].copy()
df_lst_clean = df_lst_clean.rename(columns={lst_col: "lst_raw"})
df_lst_clean["lst_raw"] = pd.to_numeric(df_lst_clean["lst_raw"], errors="coerce")

if df_lst_clean["lst_raw"].dropna().median() > 150:
    df_lst_clean["lst_celsius"] = df_lst_clean["lst_raw"] - 273.15
else:
    df_lst_clean["lst_celsius"] = df_lst_clean["lst_raw"]

df_lst_clean = df_lst_clean.dropna(subset=["lst_celsius"])
df_lst_clean = df_lst_clean[(df_lst_clean["lst_celsius"] > -15) & (df_lst_clean["lst_celsius"] < 60)]
df_lst_clean["Date"] = pd.to_datetime(df_lst_clean["Date"])

# 4. Clean Vegetation Indices: NDVI & EVI (MOD13Q1)
ndvi_col = [c for c in df_veg.columns if "NDVI" in c and "Quality" not in c][0]
evi_col = [c for c in df_veg.columns if "EVI" in c and "Quality" not in c][0]
df_veg_clean = df_veg[["NASA_ID", "Date", ndvi_col, evi_col]].copy()
df_veg_clean = df_veg_clean.rename(columns={ndvi_col: "ndvi", evi_col: "evi"})
df_veg_clean["ndvi"] = pd.to_numeric(df_veg_clean["ndvi"], errors="coerce")
df_veg_clean["evi"] = pd.to_numeric(df_veg_clean["evi"], errors="coerce")

if df_veg_clean["ndvi"].dropna().abs().median() > 2:
    df_veg_clean["ndvi"] = df_veg_clean["ndvi"] * 0.0001
    df_veg_clean["evi"] = df_veg_clean["evi"] * 0.0001

df_veg_clean = df_veg_clean.dropna(subset=["ndvi", "evi"])
df_veg_clean["Date"] = pd.to_datetime(df_veg_clean["Date"])

# 5. Temporal Nearest-Date Merge (within 12 days) per Location
df_lst_clean = df_lst_clean.sort_values("Date")
df_veg_clean = df_veg_clean.sort_values("Date")

merged = pd.merge_asof(
    df_lst_clean,
    df_veg_clean,
    on="Date",
    by="NASA_ID",
    direction="nearest",
    tolerance=pd.Timedelta("12 days")
).dropna(subset=["ndvi", "evi"])

# Merge Static Elevation & District/City Metadata
merged = merged.merge(df_dem_clean, on="NASA_ID", how="left")
merged = merged.merge(df_lookup, on="NASA_ID", how="inner")

merged["year"] = merged["Date"].dt.year
merged["month"] = merged["Date"].dt.month
merged["doy"] = merged["Date"].dt.dayofyear

# 6. Calculate Real Rural Baseline & UHI Intensity per City & Date
rural_ref = merged[merged["zone_type"] == "RuralBuffer"].groupby(["city", "Date"])["lst_celsius"].mean().reset_index()
rural_ref = rural_ref.rename(columns={"lst_celsius": "rural_baseline"})
merged = merged.merge(rural_ref, on=["city", "Date"], how="left")
merged["rural_baseline"] = merged["rural_baseline"].fillna(merged.groupby("city")["lst_celsius"].transform("min"))
merged["uhi_intensity"] = (merged["lst_celsius"] - merged["rural_baseline"]).round(2)

# 7. Assign Thermal Risk Zone based on Real Observed LST
def classify_heat(temp):
    if temp >= 38.0:
        return "Extreme Heat"
    elif temp >= 32.0:
        return "High Heat"
    elif temp >= 25.0:
        return "Moderate"
    else:
        return "Cool"

merged["heat_zone"] = merged["lst_celsius"].apply(classify_heat)
merged["lst_celsius"] = merged["lst_celsius"].round(2)
merged["rural_baseline"] = merged["rural_baseline"].round(2)
merged["ndvi"] = merged["ndvi"].round(4)
merged["evi"] = merged["evi"].round(4)
merged["elevation"] = merged["elevation"].round(1)

final_cols = [
    "Clean_ID", "district", "city", "zone_type", "Latitude", "Longitude",
    "Date", "year", "month", "doy", "elevation", "ndvi", "evi",
    "lst_celsius", "rural_baseline", "uhi_intensity", "heat_zone"
]
df_final = merged[final_cols].rename(columns={"Clean_ID": "ID", "Latitude": "lat", "Longitude": "lon"})
df_final.to_csv("data/uttarakhand_uhi.csv", index=False)

print(f"✅ SUCCESS! Merged Official NASA Dataset saved: {len(df_final)} clean records!")
print(f"Districts covered: {df_final['district'].nunique()} | Cities covered: {df_final['city'].nunique()}")
print(df_final[["district", "city", "zone_type", "elevation", "ndvi", "lst_celsius", "heat_zone"]].head(10))
