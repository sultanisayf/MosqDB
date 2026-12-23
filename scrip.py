import numpy as np
from scipy.spatial import cKDTree
import re
import pandas as pd
from rapidfuzz import fuzz, process
import reverse_geocoder as rg

# --- CONFIGURATION ---
INPUT_FILE = "mosques.csv"
OUTPUT_FILE = "mosques_grouped.csv"
NAME_COLUMN = "name"
SIMILARITY_THRESHOLD = 85
# ---------------------

COMMON_MASJID_NAMES = {
    "Rahman / Rahmah": r"\brahm[ae]?[ae]?n|\brahmah?\b",
    "Salaam / Salam": r"\bsal[ae]?[ae]?m\b",
    "Quba": r"\b[qk]ub[ae]?a?\b",
    "Madinah / Medina": r"\bmad[ie]nah?\b|\bmed[ie]nah?\b",
    "Makkah / Mecca": r"\bma[ck]{1,2}ah?\b|\bme[ck]{1,2}ah?\b",
    "Ikhlas": r"\bi[k]?hlas\b",
    "Huda": r"\bhud[ae]?a?\b",
    "Noor / Nur": r"\bn[ou]{1,2}r\b",
    "Tawheed / Tauhid": r"\btawh[ie]{1,2}d\b|\btauh[ie]{1,2}d\b",
    "Siddiq": r"\bsidd?[ie]{1,2}[qk]\b",
    "Abu Bakr": r"\babu\s*bak[ae]?r\b",
    "Muhammad": r"\bmuhamm?[ae]d\b|\bmohamm?[ae]d\b",
    "Ali": r"\bimam\s*ali\b|\bali\b",
    "Umar / Omar": r"\b[uo]mar\b",
    "Uthman / Osman": r"\b[uo][ts]hm?[ae]n\b",
    "Bilal": r"\bbil[ae]{1,2}l\b",
    "Hamzah / Hamza": r"\bhamzah?\b",
    "Ibrahim": r"\b[ie]brah[ie]{1,2}m\b",
    "Aisha": r"\ba[iy]?[e]?shah?\b",
    "Fatimah / Fatima": r"\bfat[ie]mah?\b",
    "Khadijah": r"\bkhad[ie]{1,2}jah?\b",
    "Maryam / Mariam": r"\bmar[iy][ae]m\b",
    "Taqwa": r"\bta[qk]w[ae]?a?\b",
    "Iman / Emaan": r"\b[ie]m[ae]{1,2}n\b",
    "Falah": r"\bfal[ae]{1,2}h\b",
    "Furqan": r"\bfur[qk][ae]{1,2}n\b",
    "Aqsa": r"\ba[qk]s[ae]?a?\b",
    "Islam": r"\bislam\b",
    "Quran": r"\b[qk]ur[ae]{1,2}n\b",
    "Sunnah": r"\bsunn?ah?\b",
    "Zahra": r"\bzahr[ae]?a?\b",
    "Mumin / Momin": r"\bm[ou]m[ie]{1,2}n(?:[ie]{1,2}n|[ou]n)?\b",
    "Haqq / Haq": r"\bha[qk]{1,2}\b",
    "Jihad": r"\bjih[ae]{1,2}d\b",
    "Salahuddin / Salahadeen": r"\bsalah[au]?dd?[ie]{1,2}n\b",
    "Ahlulbayt / Ahlul Bayt": r"\bahl[au]l\s*bayt\b",
    "Darul Uloom": r"\bdar[au]l\s*[uo]l[ou]{1,2}m\b",
    "MAS (Muslim American Society)": r"\bmas\b",
    "Qalam": r"\b[qk]alam\b",
    "Suffah": r"\bsuff?ah?\b",
    "Athar": r"\bath[ae]r\b",
    "Ata": r"\bata\b",
    "Ansar": r"\bans[ae]{1,2}r\b",
    "Badr": r"\bbad[ae]?r\b",
    "Jannah": r"\bjann?ah?\b",
    "Kawthar / Kauthar": r"\bkaw[th]{1,2}[ae]r\b|\bkau[th]{1,2}[ae]r\b",
    "Aziz": r"\baz[ie]{1,2}z\b",
    "Kareem / Karim": r"\bkar[ie]{1,2}m\b",
    "Malik": r"\bmal[ie]{1,2}k\b",
    "Salamah": r"\bsalamah?\b",
    "Saliheen": r"\bsal[ie]{1,2}h[ie]{1,2}n\b",
    "Shura": r"\bsh[ou]{1,2}r[ae]?a?\b",
    "Ummah": r"\bumm?ah?\b",
    "Yaseen / Yasin": r"\by[ae]s[ie]{1,2}n\b",
    "Zayd / Zaid": r"\bz[ae][iy]d\b",
    "Husayn / Hussain": r"\bhus[ae][iy]n\b",
    "Hasan / Hassan": r"\bhass?[ae]n\b",
    "Farooq / Faruq": r"\bfar[ou]{1,2}[qk]\b",
    "Habib": r"\bhab[ie]{1,2}b\b",
    "Hidayah": r"\bhid[ae]yah?\b",
    "Hikmah": r"\bhi[k]?mah?\b",
    "Ihsan": r"\bihs[ae]{1,2}n\b",
    "Ikram": r"\bi[k]r[ae]{1,2}m\b",
    "Inam": r"\bin[ae]{1,2}m\b",
    "Islah": r"\bisl[ae]{1,2}h\b",
    "Itisam": r"\bi[t]?is[ae]{1,2}m\b",
    "Jami / Jamia": r"\bjam[ie]{1,2}a?\b",
    "Mizan": r"\bm[ie]{1,2}z[ae]{1,2}n\b",
    "Mustafa": r"\bmustaf[ae]?a?\b",
    "Naim": r"\bna[ie]{1,2}m\b",
    "Nasr": r"\bnas[ae]?r\b",
    "Qadir": r"\b[qk][ae]d[ie]{1,2}r\b",
    "Rashid": r"\br[ae]sh[ie]{1,2}d\b",
    "Rida / Ridwan": r"\brid[ae]?a?\b|\bridw[ae]{1,2}n\b",
    "Sabr": r"\bsab[ae]?r\b",
    "Safa": r"\bsaf[ae]?a?\b",
    "Sahaba": r"\bsah[ae]bah?\b",
    "Tawfiq": r"\btawf[ie]{1,2}[qk]\b",
    "Wahy": r"\bwah[iy]\b",
    "Yaqeen": r"\bya[qk][ie]{1,2}n\b",
}

GENERIC_WORDS_PATTERN = (
    r"\b(masjid|masjed|mosque|musalla|musallah|islamic|muslim|muslimeen|"
    r"american|center|centre|society|association|foundation|trust|community|"
    r"circle|academy|school|collegiate|institute|learning|education|cultural|"
    r"dawah|chapter|food|distribution|services|relief|house|greater|north|"
    r"south|east|west|end|central|grand|valley|county|city|area|metro|first|"
    r"educational|downtown|cobb|gwinnett|fulton|dekalb|inc|org|the|of|for|and)\b"
)

US_REGIONS = {
    "Northeast": {
        "Connecticut", "Maine", "Massachusetts", "New Hampshire", "Rhode Island",
        "Vermont", "New Jersey", "New York", "Pennsylvania"
    },
    "Midwest": {
        "Illinois", "Indiana", "Michigan", "Ohio", "Wisconsin", "Iowa",
        "Kansas", "Minnesota", "Missouri", "Nebraska", "North Dakota", "South Dakota"
    },
    "South": {
        "Delaware", "Florida", "Georgia", "Maryland", "North Carolina",
        "South Carolina", "Virginia", "District of Columbia", "West Virginia",
        "Alabama", "Kentucky", "Mississippi", "Tennessee", "Arkansas",
        "Louisiana", "Oklahoma", "Texas"
    },
    "West": {
        "Arizona", "Colorado", "Idaho", "Montana", "Nevada", "New Mexico",
        "Utah", "Wyoming", "Alaska", "California", "Hawaii", "Oregon", "Washington"
    }
}
STATE_TO_REGION = {state: region for region, states in US_REGIONS.items() for state in states}


STATE_ABBREV = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE",
    "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA", "Hawaii": "HI",
    "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA",
    "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME",
    "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE",
    "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI",
    "South Carolina": "SC", "South Dakota": "SD", "Tennessee": "TN", "Texas": "TX",
    "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY"
}

def parse_wkt_point(geom_str):
    match = re.search(
        r"POINT\s*\(\s*([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s*\)",
        str(geom_str),
        re.IGNORECASE,
    )
    if match:
        lon = float(match.group(1))
        lat = float(match.group(2))
        return (lat, lon)
    return None


import os
import urllib.request

BLS_CROSSWALK_URL = "https://" + "www.bls.gov" + "/cew/classifications/areas/county-msa-csa-crosswalk.htm"
CBSA_CACHE = "cbsa_crosswalk.csv"

def attach_metro_areas(df):
    print("Mapping counties to official U.S. Metro Areas (BLS/Census)...")
    if not os.path.exists(CBSA_CACHE):
        try:
            req = urllib.request.Request(BLS_CROSSWALK_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            tables = pd.read_html(html)
            xw = tables[0]
            xw.to_csv(CBSA_CACHE, index=False)
        except Exception as e:
            print(f"Could not fetch BLS crosswalk ({e}); skipping metro_area.")
            df["metro_area"] = "Unknown"
            return df

    xw = pd.read_csv(CBSA_CACHE, dtype=str)
    # county_title format is "Cobb County, Georgia" -> matches county_state or county + state
    xw["_key"] = xw["county_title"].str.lower().str.strip()

    county_to_msa = (
        xw.dropna(subset=["msa_title"])
        .drop_duplicates(subset=["_key"])
        .set_index("_key")["msa_title"]
        .to_dict()
    )

    def lookup_metro(row):
        key = f"{str(row['county']).lower().strip()}, {str(row['state']).lower().strip()}"
        msa = county_to_msa.get(key)
        if msa and str(msa).strip():
            # Clean trailing " MSA" / " MicroSA" for cleaner Kepler.gl chart labels
            return re.sub(r"\s+(MSA|MicroSA)$", "", str(msa).strip())
        return "Non-Metro / Rural"

    df["metro_area"] = df.apply(lookup_metro, axis=1)
    return df

def enrich_geography(df):
    print("Reverse geocoding coordinates...")
    coords = []
    valid_indices = []

    for idx, geom in enumerate(df["geometry"]):
        parsed = parse_wkt_point(geom)
        if parsed:
            coords.append(parsed)
            valid_indices.append(idx)

    df["city"] = "Unknown"
    df["county"] = "Unknown"
    df["state"] = "Unknown"
    df["city_state"] = "Unknown"
    df["county_state"] = "Unknown"
    df["us_region"] = "Unknown"

    if coords:
        results = rg.search(coords, mode=1)
        for idx, res in zip(valid_indices, results):
            state_name = res.get("admin1", "Unknown")
            df.at[idx, "city"] = res.get("name", "Unknown")
            df.at[idx, "county"] = res.get("admin2", "Unknown")
            abbr = STATE_ABBREV.get(state_name, state_name)
            df.at[idx, "state"] = state_name
            df.at[idx, "city_state"] = f"{res.get('name', 'Unknown')}, {abbr}"
            df.at[idx, "county_state"] = f"{res.get('admin2', 'Unknown')}, {abbr}"
            df.at[idx, "us_region"] = STATE_TO_REGION.get(state_name, "Other / Non-US")

    return attach_metro_areas(df)


def preprocess_text(name):
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.lower()
    s = re.sub(r"['’`]", "", s)
    s = re.sub(r"[^\x00-\x7F]+", " ", s)
    s = re.sub(r"\([^)]*\)", " ", s)

    masjid_sub = re.search(
        r"(?:dba:|[-/])\s*(masjid\s+[-a-z0-9\s]+|[a-z0-9\s]+\s+masjid)", s
    )
    if masjid_sub:
        s = masjid_sub.group(1)
    else:
        s = re.split(r"\s+[-/]\s+", s)[0]

    s = re.sub(r"\b(bait|dar|ibad|noor|masjid)[-\s]+(ul|ur|un|al|e)[-\s]+", " ", s)
    s = re.sub(r"\b(al|ar|as|an|ash|at|az|ad|el)[-\s]+", " ", s)
    s = re.sub(r"\b(al|ar|as|an|ash|at|az|ad|el)(?!sociation)(?=[a-z]{4,})", "", s)

    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def match_canonical_name(cleaned_s):
    for canonical, pattern in COMMON_MASJID_NAMES.items():
        if re.search(pattern, cleaned_s):
            return canonical
    return None


def extract_clean_core(cleaned_s):
    s = re.sub(r"\bof\s+[a-z0-9\s]+$", "", cleaned_s)
    s = re.sub(GENERIC_WORDS_PATTERN, " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def make_phonetic_key(core_words):
    if not core_words:
        return "generic_islamic_center"
    s = re.sub(r"[^a-z]", "", core_words)
    s = re.sub(r"a+", "a", s)
    s = re.sub(r"e+", "i", s)
    s = re.sub(r"o+", "u", s)
    s = re.sub(r"u+", "u", s)
    s = s.replace("y", "i").replace("kh", "k").replace("gh", "g").replace("q", "k")
    return s if len(s) >= 2 else "generic_islamic_center"


EARTH_RADIUS_MILES = 3958.8

def latlon_to_cartesian(lat_deg, lon_deg):
    lat_rad = np.radians(lat_deg)
    lon_rad = np.radians(lon_deg)
    x = np.cos(lat_rad) * np.cos(lon_rad)
    y = np.cos(lat_rad) * np.sin(lon_rad)
    z = np.sin(lat_rad)
    return np.column_stack((x, y, z))

def add_spatial_density(df):
    print("Calculating spatial density metrics...")
    extracted = df["geometry"].str.extract(
        r"POINT\s*\(\s*([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s*\)",
        flags=re.IGNORECASE,
    )
    lon = pd.to_numeric(extracted[0], errors="coerce").to_numpy()
    lat = pd.to_numeric(extracted[1], errors="coerce").to_numpy()
    valid_mask = ~np.isnan(lat) & ~np.isnan(lon)

    df["nearest_mosque_miles"] = np.nan
    df["mosques_within_5mi"] = 0
    df["mosques_within_10mi"] = 0

    if valid_mask.sum() < 2:
        return df

    xyz = latlon_to_cartesian(lat[valid_mask], lon[valid_mask])
    tree = cKDTree(xyz)

    chord_dists, _ = tree.query(xyz, k=2)
    nearest_chord = chord_dists[:, 1]
    nearest_miles = 2 * EARTH_RADIUS_MILES * np.arcsin(np.clip(nearest_chord / 2.0, 0, 1))

    chord_5mi = 2 * np.sin(5.0 / (2 * EARTH_RADIUS_MILES))
    chord_10mi = 2 * np.sin(10.0 / (2 * EARTH_RADIUS_MILES))

    count_5mi = [len(neighbors) - 1 for neighbors in tree.query_ball_point(xyz, r=chord_5mi)]
    count_10mi = [len(neighbors) - 1 for neighbors in tree.query_ball_point(xyz, r=chord_10mi)]

    df.loc[valid_mask, "nearest_mosque_miles"] = np.round(nearest_miles, 2)
    df.loc[valid_mask, "mosques_within_5mi"] = count_5mi
    df.loc[valid_mask, "mosques_within_10mi"] = count_10mi
    return df

def run():
    print(f"Loading {INPUT_FILE}...")
    rows = []
    with open(INPUT_FILE, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)
            geom = parts[0].strip('"')
            name = parts[1].rstrip(",").strip().strip('"') if len(parts) > 1 else ""
            rows.append({"geometry": geom, "name": name})

    df = pd.DataFrame(rows)

    if not df.empty and df.iloc[0]["geometry"].lower() in ("wkt", "geometry", "point", "geom"):
        df = df.iloc[1:].reset_index(drop=True)

    df["_cleaned"] = df[NAME_COLUMN].apply(preprocess_text)
    df["grouped_name"] = df["_cleaned"].apply(match_canonical_name)

    unmatched_mask = df["grouped_name"].isna()
    df.loc[unmatched_mask, "_core"] = df.loc[unmatched_mask, "_cleaned"].apply(extract_clean_core)
    df.loc[unmatched_mask, "_key"] = df.loc[unmatched_mask, "_core"].apply(make_phonetic_key)

    fallback_df = df[unmatched_mask]
    unique_keys = fallback_df["_key"].value_counts().index.tolist()

    clean_labels = (
        fallback_df.groupby("_key")["_core"]
        .agg(lambda x: x.value_counts().index[0].strip().title())
        .to_dict()
    )

    mapping = {}
    for key in unique_keys:
        if key in mapping:
            continue
        if key == "generic_islamic_center":
            mapping[key] = "Generic Islamic Center / Masjid"
            continue

        matches = process.extract(
            key,
            unique_keys,
            scorer=fuzz.WRatio,
            score_cutoff=SIMILARITY_THRESHOLD,
            limit=None,
        )
        label = clean_labels[key]
        for match_str, score, _ in matches:
            if match_str not in mapping:
                mapping[match_str] = label

    df.loc[unmatched_mask, "grouped_name"] = df.loc[unmatched_mask, "_key"].map(mapping)

    # Add city, county, state, and us_region
    df = enrich_geography(df)
    df = add_spatial_density(df)

    # Reclassify any mosque whose leftover grouped_name matches its own city or county
    for idx, row in df.iterrows():
        g_low = str(row["grouped_name"]).lower().strip()
        city_low = str(row["city"]).lower().strip()
        county_low = str(row["county"]).lower().replace(" county", "").strip()
        if g_low and (g_low == city_low or g_low == county_low):
            df.at[idx, "grouped_name"] = "Generic Islamic Center / Masjid"

    df.drop(columns=["_cleaned", "_core", "_key"], inplace=True, errors="ignore")
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"\nSaved {len(df)} rows to {OUTPUT_FILE}.")
    print("\nTop 15 States by Mosque Count:")
    print(df["state"].value_counts().head(15))
    print("\nBreakdown by U.S. Region:")
    print(df["us_region"].value_counts())
    print("\nSpatial Density Summary (Miles):")
    print(df[["nearest_mosque_miles", "mosques_within_5mi", "mosques_within_10mi"]].describe().round(2))
    print("\nTop 15 Greater Metro Areas:")
    print(df["metro_area"].value_counts().head(15))

if __name__ == "__main__":
    run()
