import json
from pathlib import Path
import numpy as np
import pandas as pd

# Explicit mapping for DESAgri raw (state_lower, district_lower) spelling variants,
# state renames, and post-2021 splits -> canonical GADM or shapefile weight-table names.
RAW_DISTRICT_OVERRIDES = {
    # Andaman and Nicobar
    ("andaman and nicobar islands", "nicobars"): ("Andaman and Nicobar", "Nicobar Islands"),
    ("andaman and nicobar islands", "north and middle andaman"): ("Andaman and Nicobar", "North and Middle Andaman"),
    ("andaman and nicobar islands", "south andamans"): ("Andaman and Nicobar", "South Andaman"),
    # Andhra Pradesh
    ("andhra pradesh", "kadapa"): ("Andhra Pradesh", "Y.S.R."),
    ("andhra pradesh", "spsr nellore"): ("Andhra Pradesh", "Nellore"),
    ("andhra pradesh", "visakhapatanam"): ("Andhra Pradesh", "Visakhapatnam"),
    # Arunachal Pradesh (in w_new)
    ("arunachal pradesh", "leparada"): ("Arunachal Pradesh", "Lepa Rada"),
    # Assam
    ("assam", "kamrup metro"): ("Assam", "Kamrup Metropolitan"),
    ("assam", "marigaon"): ("Assam", "Morigaon"),
    # Bihar
    ("bihar", "purbi champaran"): ("Bihar", "Purba Champaran"),
    # Chhattisgarh
    ("chhattisgarh", "gariyaband"): ("Chhattisgarh", "Gariaband"),
    ("chhattisgarh", "gaurella-pendra-marwahi"): ("Chhattisgarh", "Gaurela-Pendra-Marwahi"),
    ("chhattisgarh", "kabirdham"): ("Chhattisgarh", "Kabeerdham"),
    ("chhattisgarh", "kanker"): ("Chhattisgarh", "Uttar Bastar Kanker"),
    ("chhattisgarh", "korea"): ("Chhattisgarh", "Koriya"),
    # Post-2021 Chhattisgarh splits -> parent GADM district
    ("chhattisgarh", "khairgarh chhuikhadan gandai"): ("Chhattisgarh", "Rajnandgaon"),
    ("chhattisgarh", "manendragarh chirimiri bharatpur"): ("Chhattisgarh", "Koriya"),
    ("chhattisgarh", "mohla manpur ambagarh chouki"): ("Chhattisgarh", "Rajnandgaon"),
    ("chhattisgarh", "sakti"): ("Chhattisgarh", "Janjgir-Champa"),
    ("chhattisgarh", "sarangarh bilaigarh"): ("Chhattisgarh", "Raigarh"),
    # Delhi
    ("delhi", "delhi_total"): ("NCT of Delhi", "West"),
    # Gujarat
    ("gujarat", "chhotaudepur"): ("Gujarat", "Chhota Udaipur"),
    ("gujarat", "dang"): ("Gujarat", "The Dangs"),
    ("gujarat", "dohad"): ("Gujarat", "Dahod"),
    # Himachal Pradesh
    ("himachal pradesh", "lahul and spiti"): ("Himachal Pradesh", "Lahul & Spiti"),
    # Jammu and Kashmir & Ladakh
    ("jammu and kashmir", "bandipora"): ("Jammu and Kashmir", "Bandipore"),
    ("jammu and kashmir", "leh ladakh"): ("Jammu and Kashmir", "Leh (Ladakh)"),
    ("jammu and kashmir", "rajauri"): ("Jammu and Kashmir", "Rajouri"),
    ("jammu and kashmir", "shopian"): ("Jammu and Kashmir", "Shupiyan"),
    ("ladakh", "kargil"): ("Jammu and Kashmir", "Kargil"),
    ("ladakh", "leh ladakh"): ("Jammu and Kashmir", "Leh (Ladakh)"),
    # Jharkhand
    ("jharkhand", "east singhbum"): ("Jharkhand", "Purbi Singhbhum"),
    ("jharkhand", "koderma"): ("Jharkhand", "Kodarma"),
    ("jharkhand", "sahebganj"): ("Jharkhand", "Sahibganj"),
    ("jharkhand", "saraikela kharsawan"): ("Jharkhand", "Saraikela-kharsawan"),
    ("jharkhand", "west singhbhum"): ("Jharkhand", "Pashchimi Singhbhum"),
    # Karnataka
    ("karnataka", "bengaluru urban"): ("Karnataka", "Bangalore"),
    ("karnataka", "chamarajanagar"): ("Karnataka", "Chamrajnagar"),
    ("karnataka", "chikballapur"): ("Karnataka", "Chikballapura"),
    ("karnataka", "dakshin kannad"): ("Karnataka", "Dakshina Kannada"),
    ("karnataka", "davangere"): ("Karnataka", "Davanagere"),
    ("karnataka", "uttar kannad"): ("Karnataka", "Uttara Kannada"),
    # Madhya Pradesh
    ("madhya pradesh", "khandwa"): ("Madhya Pradesh", "East Nimar"),
    ("madhya pradesh", "khargone"): ("Madhya Pradesh", "West Nimar"),
    ("madhya pradesh", "narsinghpur"): ("Madhya Pradesh", "Narsimhapur"),
    # Maharashtra
    ("maharashtra", "ahilyanagar"): ("Maharashtra", "Ahmadnagar"),
    ("maharashtra", "beed"): ("Maharashtra", "Bid"),
    ("maharashtra", "buldhana"): ("Maharashtra", "Buldana"),
    ("maharashtra", "chhatrapati sambhajinagar"): ("Maharashtra", "Aurangabad"),
    ("maharashtra", "dharashiv"): ("Maharashtra", "Osmanabad"),
    ("maharashtra", "gondia"): ("Maharashtra", "Gondiya"),
    ("maharashtra", "raigad"): ("Maharashtra", "Raigarh"),
    # Mizoram
    ("mizoram", "lawngtlai"): ("Mizoram", "Lawangtlai"),
    # Nagaland (2022 splits)
    ("nagaland", "chumoukedima"): ("Nagaland", "Dimapur"),
    ("nagaland", "nuiland"): ("Nagaland", "Dimapur"),
    ("nagaland", "shamator"): ("Nagaland", "Tuensang"),
    ("nagaland", "tseminyu"): ("Nagaland", "Kohima"),
    # Odisha
    ("odisha", "boudh"): ("Odisha", "Bauda"),
    ("odisha", "nabarangpur"): ("Odisha", "Nabarangapur"),
    # Puducherry
    ("puducherry", "pondicherry"): ("Puducherry", "Puducherry"),
    # Punjab
    ("punjab", "firozepur"): ("Punjab", "Firozpur"),
    ("punjab", "nawanshahr"): ("Punjab", "Shahid Bhagat Singh Nagar"),
    ("punjab", "s.a.s nagar"): ("Punjab", "Sahibzada Ajit Singh Nagar"),
    # Rajasthan
    ("rajasthan", "chittorgarh"): ("Rajasthan", "Chittaurgarh"),
    ("rajasthan", "dholpur"): ("Rajasthan", "Dhaulpur"),
    ("rajasthan", "jalore"): ("Rajasthan", "Jalor"),
    ("rajasthan", "jhunjhunu"): ("Rajasthan", "Jhunjhunun"),
    # Sikkim
    ("sikkim", "gangtok"): ("Sikkim", "East Sikkim"),
    ("sikkim", "geyzing"): ("Sikkim", "West Sikkim"),
    ("sikkim", "mangan"): ("Sikkim", "North Sikkim"),
    ("sikkim", "namchi"): ("Sikkim", "South Sikkim"),
    ("sikkim", "pakyong"): ("Sikkim", "East Sikkim"),
    ("sikkim", "soreng"): ("Sikkim", "West Sikkim"),
    # Tamil Nadu
    ("tamil nadu", "kallakurichi"): ("Tamil Nadu", "Kallakurichchi"),
    ("tamil nadu", "kanchipuram"): ("Tamil Nadu", "Kancheepuram"),
    ("tamil nadu", "nagapattinam"): ("Tamil Nadu", "Nagappattinam"),
    ("tamil nadu", "thenkasi"): ("Tamil Nadu", "Tenkasi"),
    ("tamil nadu", "thoothukudi"): ("Tamil Nadu", "Thoothukkudi"),
    ("tamil nadu", "tirupathur"): ("Tamil Nadu", "Tiruppattur"),
    ("tamil nadu", "villupuram"): ("Tamil Nadu", "Viluppuram"),
    # Telangana
    ("telangana", "bhadradri"): ("Telangana", "Bhadradri Kothagudem"),
    ("telangana", "jogulamba"): ("Telangana", "Jogulamba Gadwal"),
    ("telangana", "komaram bheem asifabad"): ("Telangana", "Kumuram Bheem Asifabad"),
    ("telangana", "medchal"): ("Telangana", "Medchal Malkajgiri"),
    ("telangana", "narayanapet"): ("Telangana", "Narayanpet"),
    ("telangana", "rajanna"): ("Telangana", "Rajanna Sircilla"),
    ("telangana", "rangareddi"): ("Telangana", "Ranga Reddy"),
    ("telangana", "yadadri"): ("Telangana", "Yadadri Bhuvanagiri"),
    # Merged UT
    ("the dadra & nagar haveli and daman and diu", "dadra and nagar haveli"): ("Dadra and Nagar Haveli", "Dadra and Nagar Haveli"),
    ("the dadra & nagar haveli and daman and diu", "daman"): ("Daman and Diu", "Daman"),
    # Tripura
    ("tripura", "sepahijala"): ("Tripura", "Sipahijala"),
    ("tripura", "unakoti"): ("Tripura", "Unokoti"),
    # Uttar Pradesh
    ("uttar pradesh", "kushi nagar"): ("Uttar Pradesh", "Kushinagar"),
    ("uttar pradesh", "sant kabeer nagar"): ("Uttar Pradesh", "Sant Kabir Nagar"),
    ("uttar pradesh", "sant ravidas nagar"): ("Uttar Pradesh", "Sant Ravi Das Nagar"),
    # Uttarakhand
    ("uttarakhand", "haridwar"): ("Uttarakhand", "Hardwar"),
    ("uttarakhand", "pauri garhwal"): ("Uttarakhand", "Garhwal"),
    ("uttarakhand", "rudra prayag"): ("Uttarakhand", "Rudraprayag"),
    ("uttarakhand", "udam singh nagar"): ("Uttarakhand", "Udham Singh Nagar"),
    ("uttarakhand", "uttar kashi"): ("Uttarakhand", "Uttarkashi"),
    # West Bengal
    ("west bengal", "24 paraganas north"): ("West Bengal", "North 24 Parganas"),
    ("west bengal", "24 paraganas south"): ("West Bengal", "South 24 Parganas"),
    ("west bengal", "coochbehar"): ("West Bengal", "Koch Bihar"),
    ("west bengal", "darjeeling"): ("West Bengal", "Darjiling"),
    ("west bengal", "dinajpur dakshin"): ("West Bengal", "Dakshin Dinajpur"),
    ("west bengal", "dinajpur uttar"): ("West Bengal", "Uttar Dinajpur"),
    ("west bengal", "medinipur east"): ("West Bengal", "Purba Medinipur"),
    ("west bengal", "purulia"): ("West Bengal", "Puruliya"),
}


def main():
    repo_root = Path(__file__).resolve().parent.parent
    dataset_dir = repo_root / "data"
    exports_dir = dataset_dir / "raw"
    out_dir = dataset_dir / "processed"
    results_dir = repo_root / "results"
    weights_path = out_dir / "clean_india_district_conversion_weights.csv"
    climate_path = out_dir / "district_climate_data_1997_2022.csv"
    neighbors_path = out_dir / "district_neighbors.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading canonical climate district keys...")
    df_clim = pd.read_csv(climate_path, usecols=["NAME_1", "NAME_2"])
    clim_canon = {
        (str(s).lower().strip(), str(d).lower().strip()): (str(s).strip(), str(d).strip())
        for s, d in zip(df_clim["NAME_1"], df_clim["NAME_2"])
    }
    with open(neighbors_path, "r") as f:
        neighbors_keys = set(json.load(f).keys())

    print("Loading area-weighted boundary conversion table...")
    df_weights = pd.read_csv(weights_path)
    w_new_map = {}
    for _, row in df_weights.iterrows():
        old_s = str(row["state_name"]).strip()
        old_d = str(row["old_district"]).strip()
        assert (old_s.lower(), old_d.lower()) in clim_canon, f"Old district missing from climate panel: {(old_s, old_d)}"
        new_key = (old_s.lower(), str(row["new_district"]).lower().strip())
        w_new_map.setdefault(new_key, []).append((old_s, old_d, float(row["weight_new_to_old"])))

    for new_key, targets in w_new_map.items():
        w_sum = sum(t[2] for t in targets)
        assert abs(w_sum - 1.0) < 1e-4, f"weight_new_to_old sum mismatch for {new_key}: {w_sum}"

    crop_files = sorted(exports_dir.glob("crop_*_season_year_wide.csv"))
    print(f"Found {len(crop_files)} raw crop files to harmonize.")

    seasons = ["Rabi", "Kharif", "Autumn", "Winter", "Summer", "Year"]
    extensive_cols = [f"{s}_{v}" for s in seasons for v in ("Area", "Production")]

    pipeline_audit = {}
    documented_mappings = {}

    for f in crop_files:
        print(f"Processing: {f.name}")
        df_raw = pd.read_csv(f)

        # Normalize DESAgri column typo
        df_raw = df_raw.rename(
            columns={
                "Autum_Area": "Autumn_Area",
                "Autum_Production": "Autumn_Production",
                "Autum_Yield": "Autumn_Yield",
            }
        )

        # Convert legacy -1.0 sentinel to NaN
        num_cols = df_raw.select_dtypes(include=[np.number]).columns
        df_raw[num_cols] = df_raw[num_cols].replace(-1.0, np.nan)

        area_cols = [f"{s}_Area" for s in seasons if f"{s}_Area" in df_raw.columns]
        prod_cols = [f"{s}_Production" for s in seasons if f"{s}_Production" in df_raw.columns]
        raw_total_area = float(df_raw[area_cols].sum().sum())
        raw_total_prod = float(df_raw[prod_cols].sum().sum())

        # Resolve every raw (State, District) pair to canonical GADM targets & weights
        map_rows = []
        unresolved = []
        raw_pairs = sorted(set(zip(df_raw["State"].astype(str).str.strip(), df_raw["District"].astype(str).str.strip())))
        for raw_s, raw_d in raw_pairs:
            raw_k = (raw_s.lower(), raw_d.lower())
            override = RAW_DISTRICT_OVERRIDES.get(raw_k)
            lookup_k = (override[0].lower(), override[1].lower()) if override else raw_k

            if lookup_k in clim_canon:
                cs, cd = clim_canon[lookup_k]
                map_rows.append((raw_k[0], raw_k[1], cs, cd, 1.0))
                if (raw_s, raw_d) != (cs, cd):
                    source = "override_canonical" if override else "case_normalization"
                    documented_mappings[(raw_s, raw_d, cs, cd)] = (1.0, source)
            elif lookup_k in w_new_map:
                for cs, cd, wt in w_new_map[lookup_k]:
                    map_rows.append((raw_k[0], raw_k[1], cs, cd, wt))
                    source = "override_then_area_weight" if override else "area_weight"
                    documented_mappings[(raw_s, raw_d, cs, cd)] = (round(wt, 6), source)
            else:
                unresolved.append((raw_s, raw_d))

        if unresolved:
            raise ValueError(f"Unresolved raw district pairs in {f.name}: {unresolved}")

        df_map = pd.DataFrame(map_rows, columns=["_s", "_d", "Target_State", "Target_District", "_wt"])
        df_raw["_s"] = df_raw["State"].astype(str).str.strip().str.lower()
        df_raw["_d"] = df_raw["District"].astype(str).str.strip().str.lower()
        df_merged = df_raw.merge(df_map, on=["_s", "_d"], how="left")
        assert df_merged["_wt"].notna().all(), f"Null weights after merge in {f.name}"

        # Preserve valid-production area separately so rows with Area>0 & Prod=NaN don't dilute Yield
        valid_area_cols = []
        for s in seasons:
            ac, pc = f"{s}_Area", f"{s}_Production"
            if ac in df_merged.columns and pc in df_merged.columns:
                vac = f"{s}_Valid_Area"
                df_merged[vac] = np.where(df_merged[pc].notna(), df_merged[ac], np.nan)
                valid_area_cols.append(vac)

        scale_cols = [c for c in extensive_cols if c in df_merged.columns] + valid_area_cols
        for col in scale_cols:
            df_merged[col] = df_merged[col] * df_merged["_wt"]

        agg_dict = {col: lambda x: x.sum(min_count=1) for col in scale_cols}
        df_agg = (
            df_merged.groupby(["Crop_Name", "Target_State", "Target_District", "Year"], as_index=False)
            .agg(agg_dict)
            .rename(columns={"Target_State": "State", "Target_District": "District"})
            .sort_values(by=["State", "District", "Year"])
            .reset_index(drop=True)
        )

        # Recalculate intensive variables (Yield = Production / Valid_Area)
        for s in seasons:
            vac, pc, yc = f"{s}_Valid_Area", f"{s}_Production", f"{s}_Yield"
            if vac in df_agg.columns and pc in df_agg.columns:
                df_agg[yc] = np.where((df_agg[vac] > 0) & df_agg[pc].notna(), df_agg[pc] / df_agg[vac], np.nan)
        df_agg.drop(columns=valid_area_cols, inplace=True)

        # Verification assertions (mass conservation, zero duplicates, 100% canonical match)
        assert df_agg.duplicated(["State", "District", "Year"]).sum() == 0, f"Duplicates remain in {f.name}"
        agg_keys = set(zip(df_agg["State"].str.lower(), df_agg["District"].str.lower()))
        assert all(k in clim_canon for k in agg_keys), f"Climate key mismatch in {f.name}"
        assert all(f"{s}|{d}" in neighbors_keys for s, d in agg_keys), f"Neighbors key mismatch in {f.name}"

        agg_total_area = float(df_agg[area_cols].sum().sum())
        agg_total_prod = float(df_agg[prod_cols].sum().sum())
        area_err = abs(agg_total_area - raw_total_area) / max(raw_total_area, 1.0)
        prod_err = abs(agg_total_prod - raw_total_prod) / max(raw_total_prod, 1.0)
        assert area_err < 1e-6, f"Area conservation violated in {f.name}: rel_err={area_err}"
        assert prod_err < 1e-6, f"Production conservation violated in {f.name}: rel_err={prod_err}"

        # Canonical column order
        ordered_metric_cols = [
            f"{s}_{v}" for s in seasons for v in ("Area", "Production", "Yield") if f"{s}_{v}" in df_agg.columns
        ]
        df_agg = df_agg[["Crop_Name", "State", "District", "Year"] + ordered_metric_cols]

        float_cols = [c for c in df_agg.columns if c not in ("Crop_Name", "State", "District", "Year")]
        df_agg[float_cols] = df_agg[float_cols].round(4)

        out_path = out_dir / f.name.replace(".csv", "_harmonized.csv")
        df_agg.to_csv(out_path, index=False)

        crop_key = f.name.removeprefix("crop_").removesuffix("_season_year_wide.csv")
        pipeline_audit[crop_key] = {
            "raw_file": f.name,
            "harmonized_file": out_path.name,
            "raw_rows": int(len(df_raw)),
            "raw_districts": int(len(raw_pairs)),
            "harmonized_rows": int(len(df_agg)),
            "harmonized_districts": int(len(agg_keys)),
            "raw_total_area": raw_total_area,
            "harmonized_total_area": agg_total_area,
            "area_conservation_rel_err": area_err,
            "raw_total_production": raw_total_prod,
            "harmonized_total_production": agg_total_prod,
            "prod_conservation_rel_err": prod_err,
            "climate_match_pct": 100.0,
            "neighbors_match_pct": 100.0,
        }
        print(
            f"  -> rows: {len(df_raw)} -> {len(df_agg)} | districts: {len(raw_pairs)} -> {len(agg_keys)} "
            f"| area_err={area_err:.2e} | prod_err={prod_err:.2e}"
        )

    # Save accurate mapping documentation table
    mapping_records = [
        {
            "raw_state": rs,
            "raw_district": rd,
            "harmonized_state": hs,
            "harmonized_district": hd,
            "weight": wt,
            "mapping_source": src,
        }
        for (rs, rd, hs, hd), (wt, src) in sorted(documented_mappings.items())
    ]
    pd.DataFrame(mapping_records).to_csv(out_dir / "district_name_mappings.csv", index=False)

    with open(results_dir / "pipeline_audit.json", "w") as f:
        json.dump(pipeline_audit, f, indent=4)

    print(f"\nAll {len(crop_files)} files harmonized with 100% mass conservation and zero duplicates!")


if __name__ == "__main__":
    main()
