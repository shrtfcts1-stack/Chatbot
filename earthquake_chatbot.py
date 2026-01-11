import streamlit as st
import pandas as pd
import numpy as np
import re
import os
from difflib import get_close_matches
from datetime import datetime

# NEW: sklearn for simple semantic models
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="🌎 Earthquake Assistant", layout="wide")

# ---------------------------
# 1) DATA LOADING & CLEANUP
# ---------------------------
# NOTE: Use a raw string for Windows paths to avoid \U unicode errors.
DATA_PATH = "earthquake_1995-2023.csv"

@st.cache_data(ttl=3600)
def load_earthquake_data(path=DATA_PATH):
    if not os.path.exists(path):
        return None, f"File not found: {path}"

    try:
        df = pd.read_csv(path)
    except Exception as e:
        return None, f"Error reading CSV: {e}"

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Helper to find column name variants
    def find_col(possible):
        for p in possible:
            if p in df.columns:
                return p
        return None

    col_time = find_col(['date_time', 'datetime', 'time', 'date', 'origin_time'])
    col_mag = find_col(['magnitude', 'mag', 'magnitude_value'])
    col_depth = find_col(['depth', 'depth_km', 'depth_km.'])
    col_lat = find_col(['latitude', 'lat'])
    col_lon = find_col(['longitude', 'lon', 'lng', 'long'])
    col_place = find_col(['location', 'place', 'location_name', 'place_name'])
    col_country = find_col(['country', 'countries', 'country_name'])
    col_tsunami = find_col(['tsunami'])
    col_sig = find_col(['sig', 'significance'])

    # Parse times: assume day-first (DD-MM-YYYY or similar) to avoid pandas warning
    if col_time:
        df['event_time'] = pd.to_datetime(df[col_time], errors='coerce', dayfirst=True)
    else:
        df['event_time'] = pd.NaT

    df['year'] = df['event_time'].dt.year

    if col_mag:
        df['magnitude'] = pd.to_numeric(df[col_mag], errors='coerce')
    else:
        df['magnitude'] = np.nan

    if col_depth:
        df['depth'] = pd.to_numeric(df[col_depth], errors='coerce')
    else:
        df['depth'] = np.nan

    if col_lat and col_lon:
        df['latitude'] = pd.to_numeric(df[col_lat], errors='coerce')
        df['longitude'] = pd.to_numeric(df[col_lon], errors='coerce')
    else:
        df['latitude'] = np.nan
        df['longitude'] = np.nan

    if col_place:
        df['place'] = df[col_place].astype(str)
    else:
        df['place'] = df.index.astype(str)

    if col_country:
        df['country'] = df[col_country].astype(str)
    else:
        df['country'] = df['place'].apply(lambda x: x.split(',')[-1].strip() if isinstance(x, str) and ',' in x else '')

    if col_tsunami:
        df['tsunami'] = pd.to_numeric(df[col_tsunami], errors='coerce').fillna(0).astype(int)
    else:
        df['tsunami'] = 0

    if col_sig:
        df['sig'] = pd.to_numeric(df[col_sig], errors='coerce')
    else:
        df['sig'] = np.nan

    # Final sort (latest first for internal logic)
    df = df.sort_values(by='event_time', ascending=False).reset_index(drop=True)
    return df, None


df, error = load_earthquake_data()
if df is None:
    st.error(error or "Unknown error loading dataset.")
    st.stop()

# Build auxiliary vocab lists
PLACES = df['place'].dropna().astype(str).unique().tolist()
COUNTRIES = sorted(set([c for c in df['country'].dropna().astype(str) if c != '']))

# ---------------------------
# 1.5) SMART NLP: Build intent & place TF-IDF models
# ---------------------------
@st.cache_data(ttl=3600)
def build_intent_place_models():
    # Intent examples (expandable) - semantic examples per intent
    intent_examples = {
        'recent': [
            'show recent earthquakes', 'latest quakes', 'last 10 earthquakes', 'recent seismic activity',
            'what happened recently', 'what is the latest earthquake'
        ],
        'largest': [
            'strongest earthquakes', 'top 5 strongest', 'biggest earthquakes recorded', 'highest magnitude events'
        ],
        'by_country': [
            'earthquakes in philippines', 'show earthquakes in japan', 'list earthquakes in indonesia',
            'earthquakes in usa', 'earthquakes in chile'
        ],
        'by_location': [
            'earthquake near tokyo', 'quakes in sumatra region', 'events in manila', 'near la habra'
        ],
        'magnitude_filter': [
            'show quakes above magnitude 6', 'earthquakes between 5 and 7', 'magnitudes greater than 7'
        ],
        'tsunami': [
            'show tsunamis', 'which caused tsunamis', 'tsunami related earthquakes'
        ],
        'count': [
            'how many earthquakes in 2015', 'count quakes in 2010', 'number of earthquakes in 2005'
        ],
        'explain_magnitude': [
            'what is magnitude', 'explain magnitude', 'what does magnitude mean'
        ],
        'show_map': [
            'show on map', 'display locations', 'map these events'
        ],
        'details': [
            'show details for event 5', 'details of earthquake 10', 'info about event 2'
        ]
    }

    # Vectorizer for intents
    intent_texts = []
    intent_labels = []
    for intent, texts in intent_examples.items():
        for t in texts:
            intent_texts.append(t)
            intent_labels.append(intent)

    intent_vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
    X_intent = intent_vectorizer.fit_transform(intent_texts)

    # Compute centroid for each intent label
    unique_intents = sorted(set(intent_labels))
    centroids = {}
    for intent in unique_intents:
        rows = [i for i, lab in enumerate(intent_labels) if lab == intent]
        if rows:
            centroids[intent] = X_intent[rows].mean(axis=0)

    # Vectorizer for places (helps fuzzy/semantic place matching)
    place_vectorizer = TfidfVectorizer(ngram_range=(1,2), stop_words='english')
    if PLACES:
        X_places = place_vectorizer.fit_transform(PLACES)
    else:
        X_places = None

    return {
        'intent_vectorizer': intent_vectorizer,
        'intent_centroids': centroids,
        'place_vectorizer': place_vectorizer,
        'X_places': X_places,
        'intent_examples': intent_examples
    }

models = build_intent_place_models()

INTENT_SIM_THRESHOLD = 0.48  # tuneable: lower -> more likely to pick semantic intent
PLACE_SIM_THRESHOLD = 0.45

# ---------------------------
# 2) NATURAL-LANGUAGE PARSING (hybrid: semantic + regex)
# ---------------------------
def semantic_intent_match(q: str):
    """Return (intent, score) or (None, 0) if not confident."""
    vec = models['intent_vectorizer'].transform([q])
    best_intent = None
    best_score = 0.0
    for intent, centroid in models['intent_centroids'].items():
        # centroid is a 1xN sparse matrix; compute cosine similarity
        try:
            score = cosine_similarity(vec, centroid)
            score = float(score.ravel()[0])
        except Exception:
            score = 0.0
        if score > best_score:
            best_score = score
            best_intent = intent
    if best_score >= INTENT_SIM_THRESHOLD:
        return best_intent, best_score
    return None, 0.0


def semantic_place_match(q: str):
    """Return best place match (string) or None."""
    if models['X_places'] is None:
        return None
    vec = models['place_vectorizer'].transform([q])
    sims = cosine_similarity(vec, models['X_places']).ravel()
    idx = int(np.argmax(sims))
    score = float(sims[idx])
    if score >= PLACE_SIM_THRESHOLD:
        return PLACES[idx], score
    return None


def extract_country_or_place(q: str):
    # 1) exact country
    if not q or (not PLACES and not COUNTRIES):
        return None
    for country in COUNTRIES:
        if country.lower() in q:
            return country
    # 2) semantic place match
    place_match = semantic_place_match(q)
    if place_match:
        return place_match
    # 3) fuzzy fallback
    candidates = [p for p in PLACES if len(p) > 2]
    if not candidates:
        return None
    matches = get_close_matches(q, candidates, n=1, cutoff=0.5)
    if matches:
        return matches[0]
    return None


def parse_query(query: str):
    q = (query or "").lower().strip()

    # 0) semantic intent first
    intent, score = semantic_intent_match(q)
    if intent:
        # small post-processing to extract numbers / years if present
        if intent == 'recent':
            m2 = re.search(r'(?:last|recent)\s+(\d+)', q)
            n = int(m2.group(1)) if m2 else 10
            return 'recent', {'n': n}
        if intent == 'largest':
            m2 = re.search(r'(\d+)\s*(?:largest|strongest|top)', q)
            n = int(m2.group(1)) if m2 else 10
            return 'largest', {'n': n}
        if intent in ('by_country','by_location'):
            country_or_place = extract_country_or_place(q)
            if country_or_place:
                if country_or_place in COUNTRIES:
                    return 'by_country', {'country': country_or_place}
                else:
                    return 'by_location', {'place_query': country_or_place}
            # fallback to unknown so regex handles it
        if intent == 'magnitude_filter':
            # fallthrough to the regex magnitude parser below
            pass
        if intent == 'count':
            m3 = re.search(r'\b(19|20)\d{2}\b', q)
            year = int(m3.group()) if m3 else None
            country = extract_country_or_place(q)
            return 'count', {'year': year, 'country': country}
        # handle other intents quickly
        if intent == 'tsunami':
            return 'tsunami', {}
        if intent == 'explain_magnitude':
            return 'explain_magnitude', {}
        if intent == 'show_map':
            return 'show_map', {}
        if intent == 'details':
            m = re.search(r'\b(?:show|details|info|information)\b.*\b(?:event|quake|earthquake|id)?\s*(\d+)\b', q)
            if m:
                return 'details', {'index': int(m.group(1))}

    # 1) rule-based regex parsing (previous reliable logic)
    if q in ['help', 'examples', 'what can you do', 'commands']:
        return 'help', {}
    if re.search(r'\bwhat does magnitude\b|\bexplain magnitude\b|\bwhat is magnitude\b', q):
        return 'explain_magnitude', {}
    m = re.search(r'\b(?:show|details|info|information)\b.*\b(event|quake|earthquake|id)?\s*(\d+)\b', q)
    if m:
        idx = int(m.group(2))
        return 'details', {'index': idx}
    if re.search(r'\b(recent|latest|last)\b', q):
        m2 = re.search(r'(?:last|recent)\s+(\d+)', q)
        n = int(m2.group(1)) if m2 else 10
        return 'recent', {'n': n}
    if re.search(r'\b(largest|strongest|biggest|highest magnitude|most powerful)\b', q):
        m2 = re.search(r'(\d+)\s*(?:largest|strongest|biggest|top)', q)
        n = int(m2.group(1)) if m2 else 10
        return 'largest', {'n': n}
    if 'tsunami' in q:
        return 'tsunami', {}
    if re.search(r'\bhow many\b|\bcount\b|\bnumber of\b', q):
        year = None
        m3 = re.search(r'\b(19|20)\d{2}\b', q)
        if m3:
            year = int(m3.group())
        country = extract_country_or_place(q)
        return 'count', {'year': year, 'country': country}
    if re.search(r'\b(above|greater than|greater|more than|over|>=|>|less than|below|between)\b', q) or re.search(r'\bmag(?:nitude)?\b', q):
        m_between = re.search(r'between\s*([0-9]*\.?[0-9]+)\s*(and|to|-)\s*([0-9]*\.?[0-9]+)', q)
        if m_between:
            a = float(m_between.group(1)); b = float(m_between.group(3))
            return 'magnitude_filter', {'op': 'between', 'low': min(a,b), 'high': max(a,b)}
        m_gt = re.search(r'(?:above|greater than|over|>|>=)\s*([0-9]*\.?[0-9]+)', q)
        if m_gt:
            return 'magnitude_filter', {'op': 'gt', 'val': float(m_gt.group(1))}
        m_lt = re.search(r'(?:below|less than|<|<=)\s*([0-9]*\.?[0-9]+)', q)
        if m_lt:
            return 'magnitude_filter', {'op': 'lt', 'val': float(m_lt.group(1))}
        m_eq = re.search(r'mag(?:nitude)?\s*[:=]?\s*([0-9]*\.?[0-9]+)', q)
        if m_eq:
            return 'magnitude_filter', {'op': 'approx', 'val': float(m_eq.group(1))}
    country_or_place = extract_country_or_place(q)
    if country_or_place:
        if country_or_place in COUNTRIES:
            return 'by_country', {'country': country_or_place}
        else:
            return 'by_location', {'place_query': country_or_place}
    if 'map' in q or ('where' in q and ('show' in q or 'locat' in q)):
        return 'show_map', {}
    if len(q.split()) > 3:
        return 'unknown', {}
    return 'unknown', {}

# ---------------------------
# 3) RESPONSE GENERATION & QUERY EXECUTION
# ---------------------------
def safe_fmt(value, fmt="{:.1f}", default="Unknown"):
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return fmt.format(value)
    except Exception:
        return str(value)


def format_event_row(row):
    t = row.get('event_time')
    tstr = t.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(t) else "Unknown time"
    mag = row.get('magnitude', np.nan)
    depth = row.get('depth', np.nan)
    place = row.get('place', '')
    tsunami = int(row.get('tsunami', 0)) if 'tsunami' in row.index else 0
    mag_str = safe_fmt(mag, "{:.1f}", "Unknown")
    parts = [f"On {tstr}, a magnitude {mag_str} earthquake occurred at {place}."]
    if not (isinstance(depth, float) and np.isnan(depth)):
        parts.append(f"Depth: {safe_fmt(depth, '{:.1f}', 'Unknown')} km.")
    if tsunami:
        parts.append("Tsunami: Yes.")
    return " ".join(parts)


def query_by_intent(intent, params, dataframe):
    df_local = dataframe.copy()
    if intent == 'help':
        return {"type":"help", "content":None}
    if intent == 'explain_magnitude':
        return {"type":"explain", "content": explain_magnitude_text()}
    if intent == 'recent':
        n = params.get('n', 10)
        out = df_local.sort_values(by='event_time', ascending=False).head(n)
        return {"type":"table", "content": out}
    if intent == 'largest':
        n = params.get('n', 10)
        out = df_local.sort_values(by='magnitude', ascending=False).head(n)
        return {"type":"table", "content": out}
    if intent == 'tsunami':
        out = df_local[df_local['tsunami'] == 1].sort_values(by='event_time', ascending=False).head(50)
        return {"type":"table", "content": out}
    if intent == 'count':
        year = params.get('year', None)
        country = params.get('country', None)
        subset = df_local
        if year:
            subset = subset[subset['year'] == year]
        if country:
            subset = subset[subset['country'].str.contains(country, case=False, na=False)]
        count = len(subset)
        return {"type":"count", "content": {"count": count, "year": year, "country": country}}
    if intent == 'magnitude_filter':
        op = params.get('op')
        if op == 'between':
            low = params.get('low'); high = params.get('high')
            out = df_local[(df_local['magnitude'] >= low) & (df_local['magnitude'] <= high)].sort_values(by='magnitude', ascending=False)
            return {"type":"table", "content": out}
        if op == 'gt':
            v = params.get('val')
            out = df_local[df_local['magnitude'] > v].sort_values(by='magnitude', ascending=False)
            return {"type":"table", "content": out}
        if op == 'lt':
            v = params.get('val')
            out = df_local[df_local['magnitude'] < v].sort_values(by='magnitude', ascending=False)
            return {"type":"table", "content": out}
        if op == 'approx':
            v = params.get('val')
            out = df_local[(df_local['magnitude'] >= v-0.2) & (df_local['magnitude'] <= v+0.2)].sort_values(by='event_time', ascending=False)
            return {"type":"table", "content": out}
    if intent == 'by_country':
        country = params.get('country')
        out = df_local[df_local['country'].str.contains(country, case=False, na=False)].sort_values(by='event_time', ascending=False)
        return {"type":"table", "content": out}
    if intent == 'by_location':
        place_q = params.get('place_query')
        out = df_local[df_local['place'].str.contains(place_q, case=False, na=False)].sort_values(by='event_time', ascending=False)
        return {"type":"table", "content": out}
    if intent == 'details':
        idx = params.get('index')
        if isinstance(idx, int) and 1 <= idx <= len(df_local):
            row = df_local.iloc[idx-1]
            return {"type":"detail", "content": row}
        else:
            return {"type":"error", "content": f"Index {idx} out of range (1..{len(df_local)})"}
    if intent == 'show_map':
        out = df_local.dropna(subset=['latitude','longitude']).head(200)
        return {"type":"map", "content": out}
    return {"type":"unknown", "content": None}


def explain_magnitude_text():
    return (
        "Magnitude is a measure of the energy released at the source of the earthquake. "
        "Commonly used scale is the Richter or moment magnitude (Mw). Rough guidance:\n\n"
        "- < 2.0: Micro — usually not felt.\n"
        "- 2.0–3.9: Minor — often felt but rarely causes damage.\n"
        "- 4.0–4.9: Light — noticeable shaking, minor damage possible.\n"
        "- 5.0–5.9: Moderate — can cause damage to poorly constructed buildings.\n"
        "- 6.0–6.9: Strong — can be destructive in populated areas.\n"
        "- 7.0–7.9: Major — can cause serious damage over large areas.\n"
        "- ≥ 8.0: Great — can cause tremendous damage and tsunamis in coastal areas."
    )

# ---------------------------
# 4) UI LAYOUT & MESSAGE PROCESSING (clean layout)
# ---------------------------

# ---------- TOP: TITLE + EXAMPLES ----------
st.title("🌎 Earthquake Assistant")
st.caption("Ask natural questions about earthquakes (1995–2023 dataset).")

with st.container():
    st.subheader("Example queries")
    cols = st.columns(3)
    examples = [
        "Show the strongest earthquakes",
        "Last 10 earthquakes",
        "Earthquakes in Philippines",
        "How many earthquakes in 2015?",
        "Show tsunamis",
    ]
    for i, ex in enumerate(examples):
        if cols[i % 3].button(ex, use_container_width=True):
            # append as unprocessed user message to be handled by the queue processor
            st.session_state.setdefault("messages", [])
            st.session_state.messages.append({"role": "user", "content": ex, "processed": False})

st.divider()

# ---------- CHAT HISTORY ----------
st.session_state.setdefault("messages", [
    {
        "role": "assistant",
        "content": "Hello — I can answer questions about earthquakes. Try one of the example queries above or ask your own question below."
    }
])

chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "assistant":
            st.chat_message("assistant").write(msg["content"])
        else:
            st.chat_message("user").write(msg["content"])

# ---------- INPUT (ALWAYS AT BOTTOM) ----------
query = st.chat_input("Ask about earthquakes…")

def generate_reply_text(result):
    """Turn a query_by_intent result into a short assistant reply."""
    if result["type"] == "help":
        return (
            "I understand queries like:\n"
            "• Show the strongest 5 earthquakes\n"
            "• Last 10 earthquakes\n"
            "• Earthquakes in Philippines\n"
            "• Between magnitude 6 and 8\n"
            "• Show tsunamis\n"
            "• Explain magnitude"
        )
    if result["type"] == "explain":
        return result["content"]
    if result["type"] == "count":
        info = result["content"]
        parts = []
        if info.get("year"): parts.append(f"in {info['year']}")
        if info.get("country"): parts.append(f"in {info['country']}")
        qualifiers = " ".join(parts) if parts else ""
        return f"There are {info['count']} earthquakes {qualifiers} in the dataset."
    if result["type"] == "table":
        return f"Found {len(result['content'])} matching earthquakes. Results shown below."
    if result["type"] == "detail":
        return format_event_row(result["content"])
    if result["type"] == "map":
        return f"Showing {len(result['content'])} earthquakes on the map."
    if result["type"] == "error":
        return f"Error: {result['content']}"
    return "I didn't fully understand that. Try one of the example queries above."

# If user submitted via chat_input -> process immediately (same run)
if query:
    st.session_state.setdefault("messages", [])
    # mark as processed immediately so queue processor won't re-handle it
    user_msg = {"role": "user", "content": query, "processed": True}
    st.session_state.messages.append(user_msg)

    intent, params = parse_query(query)
    result = query_by_intent(intent, params, df)

    reply = generate_reply_text(result)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.last_result = result

# ---------- PROCESS QUEUED MESSAGES (e.g. example buttons) ----------
def process_pending_messages():
    for msg in st.session_state.messages:
        if msg["role"] == "user" and not msg.get("processed", False):
            intent, params = parse_query(msg["content"])
            result = query_by_intent(intent, params, df)

            reply = generate_reply_text(result)

            st.session_state.messages.append({"role": "assistant", "content": reply})
            msg["processed"] = True
            st.session_state.last_result = result

process_pending_messages()

# ---------- RESULTS SECTION (ALWAYS BELOW CHAT) ----------
if "last_result" in st.session_state:
    result = st.session_state.last_result

    st.divider()
    st.subheader("Results")

    if result["type"] == "table":
        table = result["content"].copy()
        if table.empty:
            st.warning("No matching earthquakes found.")
        else:
            # Ensure latest events are at the BOTTOM for display
            if "event_time" in table.columns:
                table = table.sort_values(by="event_time", ascending=True)

            cols_to_show = [
                c for c in ["event_time", "magnitude", "depth", "place", "country", "tsunami"]
                if c in table.columns
            ]
            st.dataframe(table[cols_to_show].head(50), use_container_width=True)

            if {"latitude", "longitude"}.issubset(table.columns):
                if st.button("Show these on map"):
                    map_df = table.dropna(subset=["latitude", "longitude"])[["latitude", "longitude"]]
                    map_df = map_df.rename(columns={"latitude": "lat", "longitude": "lon"})
                    st.map(map_df)

    elif result["type"] == "detail":
        row = result["content"]
        st.write(format_event_row(row))
        if pd.notna(row.get("latitude")) and pd.notna(row.get("longitude")):
            st.map(pd.DataFrame([{ "lat": row["latitude"], "lon": row["longitude"] }]))

    elif result["type"] == "map":
        map_df = result["content"].dropna(subset=["latitude", "longitude"])
        map_df = map_df.rename(columns={"latitude": "lat", "longitude": "lon"})
        st.map(map_df[["lat", "lon"]])
