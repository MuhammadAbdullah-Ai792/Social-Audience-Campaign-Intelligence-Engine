"""
Project 3: Pakistan Social Audience & Campaign Intelligence Engine
ONE FILE for the whole project. Each step is a function; new steps get added here.

Setup:   pip install google-api-python-client pandas numpy scikit-learn
Run:     python project3_pipeline.py
Switch stages on/off in the RUN section below.
"""
import html
import os
import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

# =====================================================================
# SETTINGS  (change only this part)
# =====================================================================
API_KEY = ""   # paste your YouTube API key here (or set YOUTUBE_API_KEY)

SEARCHES = [
    # (brand, campaign, search query)
    ("Sapphire", "Lawn Collection", "Sapphire lawn collection"),
    ("Khaadi", "Lawn Collection", "Khaadi lawn collection"),
    ("Gul Ahmed", "Lawn Collection", "Gul Ahmed lawn collection"),
    ("Sapphire", "Review", "Sapphire lawn review Pakistan"),
    ("Khaadi", "Review", "Khaadi lawn review Pakistan"),
    ("Gul Ahmed", "Review", "Gul Ahmed lawn review Pakistan"),
    ("Mixed", "Haul", "lawn suits haul Pakistan"),
    ("Mixed", "Haul", "lawn shopping vlog Lahore"),
    ("Mixed", "Eid Collection", "Eid collection lawn 2026"),
    ("Mixed", "Eid Collection", "Eid dresses Pakistan unstitched"),
    ("Mixed", "Sale", "lawn sale 2026 Pakistan"),
    ("Mixed", "Sale", "Sapphire Khaadi Gul Ahmed sale"),
]
VIDEOS_PER_SEARCH = 25
COMMENTS_PER_VIDEO = 300
PRODUCT_CATEGORY = "Lawn suit"

# Folder where the CSV files are saved/read.
# "" = same folder as this script. Or give a full path, e.g. r"C:\Users\Muhammad\Desktop\Project3"
DATA_DIR = ""
_BASE = DATA_DIR or os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else (DATA_DIR or os.getcwd())

# File names
POSTS_RAW = os.path.join(_BASE, "posts_real.csv")
COMMENTS_RAW = os.path.join(_BASE, "comments_real.csv")
POSTS_CLEAN = os.path.join(_BASE, "posts_clean.csv")
COMMENTS_CLEAN = os.path.join(_BASE, "comments_clean.csv")

# =====================================================================
# STEP 1: DATA COLLECTION (YouTube Data API)
# =====================================================================
TODAY = datetime.now(timezone.utc)


def collect_data():
    from googleapiclient.discovery import build
    from googleapiclient.errors import HttpError

    key = API_KEY or os.environ.get("YOUTUBE_API_KEY", "")
    if not key:
        raise SystemExit("API key missing: paste it in API_KEY at the top of this file.")
    youtube = build("youtube", "v3", developerKey=key)

    def search_videos(query, limit):
        ids, token = [], None
        while len(ids) < limit:
            resp = youtube.search().list(
                q=query, part="id", type="video", regionCode="PK",
                maxResults=min(50, limit - len(ids)), pageToken=token,
            ).execute()
            ids += [i["id"]["videoId"] for i in resp["items"]]
            token = resp.get("nextPageToken")
            if not token:
                break
        return ids

    def get_video_details(video_ids):
        rows = []
        for i in range(0, len(video_ids), 50):
            resp = youtube.videos().list(
                part="snippet,statistics", id=",".join(video_ids[i:i + 50])
            ).execute()
            for v in resp["items"]:
                s, st = v["snippet"], v["statistics"]
                published = datetime.fromisoformat(s["publishedAt"].replace("Z", "+00:00"))
                rows.append({
                    "post_id": v["id"],
                    "title": s["title"],
                    "platform": "YouTube",
                    "content_type": "Video",
                    "product_category": PRODUCT_CATEGORY,
                    "likes": int(st.get("likeCount", 0)),
                    "comments_count": int(st.get("commentCount", 0)),
                    "shares": None,  # YouTube does not give shares publicly
                    "views": int(st.get("viewCount", 0)),
                    "days_since_post": (TODAY - published).days,
                    "source_url": f"https://www.youtube.com/watch?v={v['id']}",
                    "collection_date": TODAY.date().isoformat(),
                    "data_source": "real",
                })
        return rows

    def get_comments(video_id, limit):
        rows, token = [], None
        while len(rows) < limit:
            try:
                resp = youtube.commentThreads().list(
                    part="snippet", videoId=video_id, maxResults=100,
                    order="relevance", textFormat="plainText", pageToken=token,
                ).execute()
            except HttpError as e:
                print(f"  skipped {video_id}: {e.resp.status} (comments disabled?)")
                break
            for item in resp["items"]:
                c = item["snippet"]["topLevelComment"]["snippet"]
                rows.append({
                    "post_id": video_id,
                    "comment_text": c["textDisplay"],
                    "comment_likes": c.get("likeCount", 0),
                    "published_at": c["publishedAt"],
                    "source_url": f"https://www.youtube.com/watch?v={video_id}",
                    "collection_date": TODAY.date().isoformat(),
                    "data_source": "real",
                })
            token = resp.get("nextPageToken")
            if not token:
                break
        return rows[:limit]

    all_posts, all_comments = [], []
    for brand, campaign, query in SEARCHES:
        print(f"Searching: {query}")
        posts = get_video_details(search_videos(query, VIDEOS_PER_SEARCH))
        for p in posts:
            p["brand"], p["campaign"] = brand, campaign
        all_posts += posts
        for p in posts:
            if p["comments_count"] == 0:   # nothing to fetch, save quota
                continue
            all_comments += get_comments(p["post_id"], COMMENTS_PER_VIDEO)
        print(f"  {len(posts)} videos collected")

    posts_df = pd.DataFrame(all_posts).drop_duplicates("post_id")
    comments_df = pd.DataFrame(all_comments).drop_duplicates(["post_id", "comment_text"])
    posts_df.to_csv(POSTS_RAW, index=False, encoding="utf-8-sig")
    comments_df.to_csv(COMMENTS_RAW, index=False, encoding="utf-8-sig")
    print(f"Saved {len(posts_df)} posts and {len(comments_df)} comments")


# =====================================================================
# STEP 2: DATA CLEANING
# =====================================================================
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF"
    "\U0000FE00-\U0000FE0F\U0000200D]+",
    flags=re.UNICODE,
)
URDU_CHARS_RE = re.compile(r"[\u0600-\u06FF]")

SPELLING_MAP = {
    "bohat": ["bohot", "boht", "bahut", "bhut", "buhat", "bohut"],
    "kitne": ["kitnay", "kitny", "kitnai"],
    "kya": ["kia", "kiya"],
    "nahi": ["nahin", "nhi", "nai", "nahe", "nahii"],
    "hai": ["hay", "hae"],
    "hain": ["hen", "hyn"],
    "mein": ["main", "mei", "mn"],
    "kaise": ["kaisay", "kese", "kesay", "kaisy"],
    "bhi": ["bhe", "bi"],
    "aap": ["ap", "app"],
    "qeemat": ["keemat", "qimat"],
    "kapra": ["kapda", "kapray", "kapde"],
    "delivery": ["dilevery", "delievery", "delivary"],
    "plz": ["pls", "plss", "please"],
}
VARIANT_TO_STD = {v: std for std, vs in SPELLING_MAP.items() for v in vs}

ROMAN_URDU_WORDS = {
    "kya", "hai", "hain", "nahi", "bohat", "kitne", "mein", "kaise", "bhi", "aur",
    "aap", "ka", "ki", "ke", "ko", "se", "ho", "hoga", "hogi", "karo", "kar",
    "dein", "den", "bhai", "qeemat", "kapra", "bhejo", "chahiye", "wala", "wali",
    "acha", "achi", "achha", "bekar", "mehnga", "mehngi", "sasta", "sasti",
    "kab", "kahan", "kidhar", "abhi", "bas", "lekin", "magar", "agar", "tha",
    "thi", "mujhe", "hamare", "apni", "apna", "yeh", "woh", "jee", "ji",
    "shukriya", "mashallah", "inshallah", "subhanallah",
}


def clean_text(text):
    text = html.unescape(str(text))
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = EMOJI_RE.sub(" ", text)
    text = text.lower()
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)          # sooooo -> soo
    text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)    # remove punctuation
    text = re.sub(r"\d+", " ", text)                      # remove numbers
    tokens = [VARIANT_TO_STD.get(t, t) for t in text.split()]
    return " ".join(tokens).strip()


def detect_language(clean):
    letters = re.sub(r"\s", "", clean)
    if not letters:
        return "Unknown"
    if len(URDU_CHARS_RE.findall(letters)) / len(letters) > 0.3:
        return "Urdu"
    hits = sum(1 for t in clean.split() if t in ROMAN_URDU_WORDS)
    return "Roman Urdu" if hits >= 1 else "English"


def clean_data():
    for f in (POSTS_RAW, COMMENTS_RAW):
        if not os.path.exists(f):
            raise SystemExit(
                f"File not found: {f}\n"
                "Fix: (1) put posts_real.csv and comments_real.csv in this folder, or\n"
                "     (2) set DATA_DIR at the top to the folder that has them, or\n"
                "     (3) set RUN_COLLECT = True (and paste API_KEY) to collect them again."
            )
    posts = pd.read_csv(POSTS_RAW)
    comments = pd.read_csv(COMMENTS_RAW)
    print(f"Loaded: {len(posts)} posts, {len(comments)} comments")

    # ---- posts ----
    posts = posts.drop_duplicates("post_id").copy()
    posts["shares"] = posts["shares"].fillna(0)
    posts["engagement_total"] = posts["likes"] + posts["comments_count"] + posts["shares"]
    posts["engagement_rate"] = np.where(
        posts["views"] > 0, posts["engagement_total"] / posts["views"], np.nan
    )
    posts = posts.dropna(subset=["engagement_rate"])

    # ---- comments ----
    comments = comments.copy()
    comments["comment_original"] = comments["comment_text"]
    comments["comment_clean"] = comments["comment_text"].apply(clean_text)
    before = len(comments)
    comments = comments[comments["comment_clean"].str.len() >= 3]
    comments = comments.drop_duplicates(["post_id", "comment_clean"])
    comments = comments[comments["post_id"].isin(posts["post_id"])]
    print(f"Comments: {before} -> {len(comments)} after cleaning")
    comments["language_type"] = comments["comment_clean"].apply(detect_language)
    comments["word_count"] = comments["comment_clean"].str.split().str.len()

    posts.to_csv(POSTS_CLEAN, index=False, encoding="utf-8-sig")
    comments.drop(columns=["comment_text"]).to_csv(
        COMMENTS_CLEAN, index=False, encoding="utf-8-sig"
    )

    print(f"Posts kept: {len(posts)}")
    print("\nLanguage mix:\n", comments["language_type"].value_counts())
    print("\nPosts per campaign:\n", posts["campaign"].value_counts())
    print("\nMedian engagement rate by campaign:\n",
          posts.groupby("campaign")["engagement_rate"].median().round(4))


# =====================================================================
# STEP 3: COMMENT CLUSTERING  ("What does the audience want?")
# =====================================================================
N_CLUSTERS = None        # None = pick best k automatically; or set e.g. 8
K_RANGE = range(4, 11)   # k values tried when N_CLUSTERS is None
COMMENTS_CLUSTERED = os.path.join(_BASE, "comments_clustered.csv")
CLUSTER_SUMMARY = os.path.join(_BASE, "cluster_summary.csv")
CLUSTER_BY_CAMPAIGN = os.path.join(_BASE, "cluster_by_campaign.csv")

# Keywords used ONLY to suggest a readable name for each cluster.
# (The clusters themselves are found by the algorithm, not by these words.)
THEMES = {
    "Price inquiry": {"price", "rate", "qeemat", "paisay", "paise", "rs", "rupees", "cost",
                      "mehnga", "mehngi", "sasta", "sasti", "expensive", "costly", "kitne"},
    "Delivery / order status": {"delivery", "shipping", "courier", "dispatch", "deliver",
                                "received", "arrived", "parcel", "tracking", "order", "ordered"},
    "Discount / sale": {"discount", "sale", "off", "offer", "promo", "voucher", "code", "coupon"},
    "Availability / store": {"available", "availability", "stock", "store", "branch", "karachi",
                             "lahore", "islamabad", "city", "outlet", "online", "shop"},
    "Fabric / quality": {"fabric", "quality", "cotton", "lawn", "material", "stitching",
                         "print", "kapra", "colour", "color", "design"},
    "Size / fitting": {"size", "small", "medium", "large", "length", "fitting", "fit"},
    "Purchase interest": {"buy", "want", "need", "chahiye", "inbox", "dm", "details",
                          "contact", "number", "whatsapp", "bhejo"},
    "Praise": {"beautiful", "nice", "love", "awesome", "mashallah", "gorgeous", "pretty",
               "acha", "achi", "lovely", "stunning", "wow", "amazing", "best"},
    "Creator / video feedback": {"video", "vlog", "channel", "subscribe", "review", "thanks",
                                 "thank", "shukriya", "giveaway", "watching"},
}

# Very common words that carry no meaning for grouping
STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "it", "this", "that", "and", "or", "to",
    "of", "in", "on", "for", "with", "i", "you", "me", "my", "we", "so", "be", "have", "has",
    "do", "does", "can", "will", "just", "all", "very", "too", "at", "as", "but", "not",
    "ka", "ki", "ke", "ko", "se", "hai", "hain", "mein", "aur", "bhi", "ho", "tha", "thi",
    "yeh", "woh", "kar", "kya", "ap", "aap", "jee", "ji",
}


def cluster_comments():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import normalize

    comments = pd.read_csv(COMMENTS_CLEAN)
    posts = pd.read_csv(POSTS_CLEAN)
    comments["comment_clean"] = comments["comment_clean"].fillna("").astype(str)
    comments = comments[comments["word_count"] >= 2].reset_index(drop=True)
    print(f"Clustering {len(comments)} comments (2+ words)")

    # ---- 1. Text -> numbers (TF-IDF), then compress (SVD) ----
    tfidf = TfidfVectorizer(
        ngram_range=(1, 2), min_df=3, max_df=0.5, max_features=8000,
        stop_words=list(STOPWORDS),
    )
    X = tfidf.fit_transform(comments["comment_clean"])
    terms = np.array(tfidf.get_feature_names_out())
    n_comp = max(2, min(100, X.shape[1] - 1))
    Xr = normalize(TruncatedSVD(n_components=n_comp, random_state=42).fit_transform(X))

    # ---- 2. Choose k (silhouette: higher = cleaner groups) ----
    if N_CLUSTERS is None:
        best_k, best_score = None, -1
        for k in K_RANGE:
            labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Xr)
            score = silhouette_score(Xr, labels, sample_size=min(3000, len(Xr)), random_state=42)
            print(f"  k={k}: silhouette={score:.3f}")
            if score > best_score:
                best_k, best_score = k, score
        k = best_k
        print(f"Best k = {k} (silhouette {best_score:.3f})")
    else:
        k = N_CLUSTERS
    comments["cluster_id"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(Xr)

    # ---- 3. Describe each cluster: top terms + suggested name ----
    rows, names = [], {}
    for cid in sorted(comments["cluster_id"].unique()):
        idx = np.where(comments["cluster_id"].values == cid)[0]
        mean_tfidf = np.asarray(X[idx].mean(axis=0)).ravel()
        top_terms = ", ".join(terms[mean_tfidf.argsort()[::-1][:8]])

        token_sets = comments.loc[idx, "comment_clean"].str.split().apply(set)
        theme_share = {
            t: float(np.mean([bool(ts & words) for ts in token_sets]))
            for t, words in THEMES.items()
        }
        best_theme, share = max(theme_share.items(), key=lambda kv: kv[1])
        theme = best_theme if share >= 0.15 else "General / Other"
        names[cid] = f"C{cid}: {theme}"

        lang = comments.loc[idx, "language_type"].value_counts(normalize=True).round(2).to_dict()
        examples = comments.loc[idx].sort_values("comment_likes", ascending=False)
        rows.append({
            "cluster_id": cid, "cluster_name": names[cid], "size": len(idx),
            "percent": round(100 * len(idx) / len(comments), 1),
            "top_terms": top_terms, "theme_match_share": round(share, 2),
            "language_mix": lang,
            "example_comments": " || ".join(examples["comment_original"].head(3).str[:90]),
        })
    comments["cluster_name"] = comments["cluster_id"].map(names)
    summary = pd.DataFrame(rows).sort_values("size", ascending=False)

    # ---- 4. Which clusters appear in which campaign? ----
    merged = comments.merge(posts[["post_id", "brand", "campaign"]], on="post_id", how="left")
    by_campaign = pd.crosstab(merged["campaign"], merged["cluster_name"], normalize="index").round(3)

    comments.to_csv(COMMENTS_CLUSTERED, index=False, encoding="utf-8-sig")
    summary.to_csv(CLUSTER_SUMMARY, index=False, encoding="utf-8-sig")
    by_campaign.to_csv(CLUSTER_BY_CAMPAIGN, encoding="utf-8-sig")

    pd.set_option("display.max_colwidth", 70, "display.width", 200)
    print("\n=== CLUSTER SUMMARY ===")
    print(summary[["cluster_name", "size", "percent", "top_terms"]].to_string(index=False))
    print("\nTip: check top_terms and example_comments in cluster_summary.csv, then rename "
          "clusters if the suggested name looks wrong.")


# =====================================================================
# STEP 4: CONTENT PERFORMANCE + ANOMALY DETECTION
#         ("Which content attracts attention?" / "Which patterns are unusual?")
# =====================================================================
MIN_VIEWS = 500               # posts with fewer views are too small to judge (rate is unreliable)
CONTAMINATION = 0.05          # Isolation Forest: expect ~5% of posts to be unusual
Z_LIMIT = 3.5                 # engagement z-score limit inside a campaign
MIN_COMMENTS_FOR_PATTERN = 15 # posts with fewer comments are skipped for comment-pattern check
CAMPAIGN_PERFORMANCE = os.path.join(_BASE, "campaign_performance.csv")
POST_ANOMALIES = os.path.join(_BASE, "post_anomalies.csv")


def _robust_z(s):
    """z-score using median/MAD, so extreme posts do not distort the baseline."""
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        return pd.Series(0.0, index=s.index)
    return 0.6745 * (s - med) / mad


def content_performance(posts):
    perf = posts.groupby("campaign").agg(
        posts=("post_id", "count"),
        median_views=("views", "median"),
        median_likes=("likes", "median"),
        median_comments=("comments_count", "median"),
        median_engagement_rate=("engagement_rate", "median"),
    ).round(4).sort_values("median_engagement_rate", ascending=False)
    perf.to_csv(CAMPAIGN_PERFORMANCE, encoding="utf-8-sig")
    print("=== CAMPAIGN PERFORMANCE (sorted by median engagement rate) ===")
    print(perf.to_string())
    return perf


def detect_anomalies():
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler

    posts = pd.read_csv(POSTS_CLEAN)
    n_all = len(posts)
    posts = posts[posts["views"] >= MIN_VIEWS].reset_index(drop=True)
    print(f"Excluded {n_all - len(posts)} posts with fewer than {MIN_VIEWS} views "
          f"(rates on tiny view counts are unreliable). Analysing {len(posts)} posts.\n")
    content_performance(posts)

    # ---- features (all per-view, so big and small videos are comparable) ----
    posts["log_views"] = np.log1p(posts["views"])
    posts["log_eng"] = np.log(posts["engagement_rate"] + 1e-6)
    posts["like_rate"] = posts["likes"] / posts["views"].clip(lower=1)
    posts["comment_rate"] = posts["comments_count"] / posts["views"].clip(lower=1)
    posts["log_days"] = np.log1p(posts["days_since_post"])

    # ---- A. compare each post with comparable posts (same campaign) ----
    global_z = _robust_z(posts["log_eng"])
    eng_z = posts.groupby("campaign")["log_eng"].transform(_robust_z)
    small = posts.groupby("campaign")["post_id"].transform("count") < 8
    posts["engagement_z"] = np.where(small, global_z, eng_z).round(2)

    # ---- B. overall unusual profile (Isolation Forest) ----
    feats = ["log_views", "log_eng", "like_rate", "comment_rate", "log_days"]
    Xs = StandardScaler().fit_transform(posts[feats])
    iso = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=42)
    iso_label = iso.fit_predict(Xs)
    posts["anomaly_score"] = (-iso.decision_function(Xs)).round(3)   # higher = more unusual
    posts["iso_flag"] = iso_label == -1

    # ---- C. unusual comment pattern (needs Step 3 output) ----
    posts["comment_pattern_note"] = ""
    if os.path.exists(COMMENTS_CLUSTERED):
        cc = pd.read_csv(COMMENTS_CLUSTERED)
        cc["theme"] = cc["cluster_name"].str.split(": ", n=1).str[1]
        counts = cc.groupby("post_id").size()
        share = pd.crosstab(cc["post_id"], cc["theme"], normalize="index")
        share = share[counts.reindex(share.index) >= MIN_COMMENTS_FOR_PATTERN]
        if len(share) >= 10:
            z = (share - share.mean()) / share.std(ddof=0).replace(0, np.nan)
            for pid in share.index:
                theme = z.loc[pid].idxmax()
                if z.loc[pid, theme] >= 2.5 and share.loc[pid, theme] >= 0.20:
                    note = f"unusually many '{theme}' comments ({share.loc[pid, theme]:.0%})"
                    posts.loc[posts["post_id"] == pid, "comment_pattern_note"] = note
    else:
        print("(Step 3 output not found: comment-pattern check skipped)")

    # ---- combine into reasons ----
    def reasons(r):
        out = []
        if abs(r["engagement_z"]) >= Z_LIMIT:
            kind = "very HIGH" if r["engagement_z"] > 0 else "very LOW"
            out.append(f"{kind} engagement for its campaign (z={r['engagement_z']})")
        if r["iso_flag"]:
            out.append("unusual overall profile (views/likes/comments mix)")
        if r["comment_pattern_note"]:
            out.append(r["comment_pattern_note"])
        return "; ".join(out)

    posts["reasons"] = posts.apply(reasons, axis=1)
    posts["anomaly_flag"] = posts["reasons"] != ""
    posts["n_reasons"] = posts["reasons"].apply(lambda s: 0 if not s else s.count(";") + 1)

    out = posts.sort_values(["n_reasons", "anomaly_score"], ascending=False)
    cols = ["post_id", "title", "brand", "campaign", "views", "likes", "comments_count",
            "engagement_rate", "engagement_z", "anomaly_score", "anomaly_flag", "reasons",
            "source_url"]
    out[cols].to_csv(POST_ANOMALIES, index=False, encoding="utf-8-sig")

    flagged = out[out["anomaly_flag"]]
    print(f"\n=== UNUSUAL POSTS: {len(flagged)} of {len(posts)} flagged ===")
    show = flagged.head(15).copy()
    show["title"] = show["title"].str[:40]
    print(show[["post_id", "title", "campaign", "views", "engagement_rate", "reasons"]]
          .to_string(index=False))
    print(f"\nFull list: {POST_ANOMALIES}  (open the source_url of top posts and look at them)")


# =====================================================================
# STEP 5: RECOMMENDATIONS  ("What should the marketing team do next?")
# =====================================================================
RECOMMENDATIONS = os.path.join(_BASE, "recommendations.csv")

# Draft action for each audience need (area = content / promotion / customer service / testing)
ACTIONS = {
    "Price inquiry": [
        ("Content", "Show the price in the caption, on-screen text and a pinned comment so viewers do not need to ask."),
        ("Customer service", "Prepare a one-line reply template with price and where to buy."),
    ],
    "Delivery / order status": [
        ("Customer service", "Publish delivery timelines per city and an order-tracking link; assign someone to answer delivery comments within 24 hours."),
    ],
    "Discount / sale": [
        ("Promotion", "Test a clear discount code or sale date announcement, since viewers keep asking about offers."),
    ],
    "Availability / store": [
        ("Content", "Add city-wise availability (online, store, branch) to the video description and pinned comment."),
        ("Customer service", "Keep a short FAQ answer ready for 'is this available in my city?'."),
    ],
    "Fabric / quality": [
        ("Content", "Add fabric close-ups, wash/feel details and colour-in-daylight shots to product videos."),
    ],
    "Size / fitting": [
        ("Content", "Add a size chart or fitting note in the description; show the model's height and size."),
    ],
    "Purchase interest": [
        ("Customer service", "Reply fast to 'inbox me' / 'details' comments and put a buy link or WhatsApp number in the description; these viewers are ready to buy."),
    ],
    "Praise": [
        ("Content", "Study which designs and colours get praise and feature them again in future posts."),
    ],
    "Creator / video feedback": [
        ("Content", "Work with creators whose videos start conversations; add a call-to-action (link, offer) to creator videos."),
    ],
}
PRIORITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def _priority(share):
    return "High" if share >= 0.15 else "Medium" if share >= 0.08 else "Low"


def generate_recommendations():
    for f in (COMMENTS_CLUSTERED, POSTS_CLEAN):
        if not os.path.exists(f):
            raise SystemExit(f"Missing {f}. Run the earlier steps first (RUN_CLEAN, RUN_CLUSTER).")
    cc = pd.read_csv(COMMENTS_CLUSTERED)
    posts = pd.read_csv(POSTS_CLEAN)
    cc["theme"] = cc["cluster_name"].str.split(": ", n=1).str[1]
    m = cc.merge(posts[["post_id", "campaign"]], on="post_id", how="left")
    total = len(cc)
    rows = []

    # ---- A. audience needs (from comment clusters) ----
    theme_counts = cc["theme"].value_counts()
    camp_theme = pd.crosstab(m["campaign"], m["theme"], normalize="index")
    camp_n = m["campaign"].value_counts()
    for theme, n in theme_counts.items():
        if theme not in ACTIONS:
            continue
        share = n / total
        note = ""
        col = camp_theme[theme]
        col = col[camp_n.reindex(col.index) >= 100]
        if len(col):
            best = col.idxmax()
            if col[best] >= 1.3 * share:
                note = f" Strongest in the '{best}' campaign ({col[best]:.0%} of its comments)."
        for area, text in ACTIONS[theme]:
            rows.append({
                "priority": _priority(share), "area": area, "theme": theme,
                "recommendation": text,
                "evidence": f"{n} of {total} comments ({share:.0%}) are about '{theme}'.{note}",
                "share": share,
            })

    # ---- B. content / campaign performance ----
    big = posts[posts["views"] >= MIN_VIEWS]
    perf = big.groupby("campaign")["engagement_rate"].median().sort_values(ascending=False)
    if len(perf) >= 2:
        b, w = perf.index[0], perf.index[-1]
        rows.append({
            "priority": "Medium", "area": "Content", "theme": "Campaign performance",
            "recommendation": f"Make more '{b}' style content; review why '{w}' content gets less engagement before spending more on it.",
            "evidence": f"Median engagement rate: {b} = {perf[b]:.2%}, {w} = {perf[w]:.2%} (posts with {MIN_VIEWS}+ views).",
            "share": 0.1,
        })

    # ---- C. unusual posts (from Step 4) ----
    if os.path.exists(POST_ANOMALIES):
        a = pd.read_csv(POST_ANOMALIES)
        a = a[a["views"] >= MIN_VIEWS]
        high = a[a["reasons"].fillna("").str.contains("very HIGH")].head(3)
        low = a[a["reasons"].fillna("").str.contains("very LOW")].sort_values("views", ascending=False).head(3)
        for _, r in high.iterrows():
            rows.append({
                "priority": "Medium", "area": "Content", "theme": "Unusual post (high)",
                "recommendation": "Study this post (format, hook, caption, timing) and copy what worked.",
                "evidence": f"'{str(r['title'])[:50]}' ({r['campaign']}): {r['reasons']}. {r['source_url']}",
                "share": 0.1,
            })
        for _, r in low.iterrows():
            rows.append({
                "priority": "Medium", "area": "Campaign testing", "theme": "Unusual post (low)",
                "recommendation": "Lots of views but little interaction: add a clear call-to-action and check whether comments are disabled or the audience is wrong.",
                "evidence": f"'{str(r['title'])[:50]}' ({r['campaign']}), {int(r['views']):,} views: {r['reasons']}. {r['source_url']}",
                "share": 0.1,
            })

    # ---- D. campaign testing ----
    fixable = {"Price inquiry", "Delivery / order status", "Discount / sale",
               "Availability / store", "Fabric / quality", "Size / fitting"}
    known = theme_counts[[t for t in theme_counts.index if t in fixable]]
    if len(known):
        top = known.index[0]
        rows.append({
            "priority": "Medium", "area": "Campaign testing", "theme": top,
            "recommendation": f"A/B test two versions of the next post (e.g. with and without the fix for '{top}') and compare the share of '{top}' comments and engagement rate.",
            "evidence": f"'{top}' is the most common unmet audience need ({known.iloc[0] / total:.0%} of comments).",
            "share": 0.1,
        })

    df = pd.DataFrame(rows)
    df["p"] = df["priority"].map(PRIORITY_ORDER)
    df = df.sort_values(["p", "share"], ascending=[True, False]).drop(columns=["p", "share"])
    df.to_csv(RECOMMENDATIONS, index=False, encoding="utf-8-sig")

    print(f"=== RECOMMENDATIONS ({len(df)}) ===")
    for area, g in df.groupby("area", sort=False):
        print(f"\n[{area}]")
        for _, r in g.iterrows():
            print(f"  ({r['priority']}) {r['recommendation']}\n      Evidence: {r['evidence']}")
    print(f"\nSaved: {RECOMMENDATIONS}")
    print("Note: these are rule-based drafts. Read example comments in cluster_summary.csv "
          "and adjust the wording before putting them in your report.")


# =====================================================================
# STEP 6: DASHBOARD (Streamlit web app) - the "small web application"
#   Start with:  streamlit run project3_pipeline.py
#   (pip install streamlit). Needs the output files from Steps 2-5.
# =====================================================================
def _running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:          # older Streamlit has no suppress_warning option
            import logging
            logging.getLogger("streamlit").setLevel(logging.ERROR)
            return get_script_run_ctx() is not None
    except Exception:
        return False


def run_dashboard():
    import streamlit as st

    st.set_page_config(page_title="Pakistan Social Audience Intelligence", layout="wide")

    @st.cache_data
    def load(path):
        return pd.read_csv(path) if os.path.exists(path) else None

    posts = load(POSTS_CLEAN)
    cc = load(COMMENTS_CLUSTERED)
    summ = load(CLUSTER_SUMMARY)
    anom = load(POST_ANOMALIES)
    recs = load(RECOMMENDATIONS)

    st.title("Pakistan Social Audience & Campaign Intelligence Engine")
    st.caption("Lawn suits | public YouTube videos and comments | clustering-based analysis")

    if posts is None:
        st.error(f"{POSTS_CLEAN} not found. Run Step 2 (RUN_CLEAN = True) with python first.")
        st.stop()

    # ---------------- sidebar filters ----------------
    st.sidebar.header("Filters")
    campaigns = sorted(posts["campaign"].dropna().unique())
    sel_camp = st.sidebar.multiselect("Campaign", campaigns, default=campaigns)
    brands = sorted(posts["brand"].dropna().unique())
    sel_brand = st.sidebar.multiselect("Brand", brands, default=brands)
    min_views = st.sidebar.slider("Minimum views", 0, 5000, MIN_VIEWS, step=100)
    if st.sidebar.button("Reload data files"):
        st.cache_data.clear()
        st.rerun()

    fp = posts[posts["campaign"].isin(sel_camp) & posts["brand"].isin(sel_brand)
               & (posts["views"] >= min_views)].copy()
    ids = set(fp["post_id"])
    fc = None
    if cc is not None:
        cc = cc.copy()
        cc["theme"] = cc["cluster_name"].str.split(": ", n=1).str[1]
        fc = cc[cc["post_id"].isin(ids)].merge(posts[["post_id", "campaign"]], on="post_id", how="left")

    # ---------------- KPIs ----------------
    flagged = 0
    if anom is not None:
        flagged = int(anom[anom["post_id"].isin(ids) & anom["anomaly_flag"]].shape[0])
    top_need = "n/a"
    if fc is not None and len(fc):
        vc = fc[fc["theme"] != "General / Other"]["theme"].value_counts()
        if len(vc):
            top_need = f"{vc.index[0]} ({vc.iloc[0] / len(fc):.0%})"
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Posts", f"{len(fp):,}")
    k2.metric("Comments", f"{0 if fc is None else len(fc):,}")
    k3.metric("Unusual posts", flagged)
    k4.metric("Top audience need", top_need)

    t1, t2, t3, t4, t5 = st.tabs([
        "1. Content", "2-4. Audience", "3. Unusual posts", "5. Recommendations", "About the data"])

    # ---------------- 1. content performance ----------------
    with t1:
        st.subheader("Which content attracts attention?")
        if len(fp) == 0:
            st.info("No posts match the filters.")
        else:
            perf = fp.groupby("campaign").agg(
                posts=("post_id", "count"), median_views=("views", "median"),
                median_likes=("likes", "median"), median_comments=("comments_count", "median"),
                median_engagement_rate=("engagement_rate", "median"),
            ).round(4).sort_values("median_engagement_rate", ascending=False)
            c1, c2 = st.columns(2)
            c1.markdown("**Median engagement rate by campaign** (likes + comments per view)")
            c1.bar_chart(perf["median_engagement_rate"])
            c2.markdown("**Median views by campaign** (attention)")
            c2.bar_chart(perf["median_views"])
            st.dataframe(perf)
            sc = fp.assign(log10_views=np.log10(fp["views"].clip(lower=1)))
            st.markdown("**Each post: views (log10) vs engagement rate**")
            st.scatter_chart(sc, x="log10_views", y="engagement_rate", color="campaign")
            st.markdown("**Top 10 posts by engagement rate**")
            top = fp.sort_values("engagement_rate", ascending=False).head(10)
            st.dataframe(top[["title", "brand", "campaign", "views", "likes", "comments_count",
                              "engagement_rate", "source_url"]], hide_index=True,
                         column_config={"source_url": st.column_config.LinkColumn("Video")})

    # ---------------- 2-4. audience ----------------
    with t2:
        st.subheader("What does the audience want?")
        if fc is None or len(fc) == 0:
            st.info("No clustered comments. Run Step 3 (RUN_CLUSTER = True).")
        else:
            theme_share = fc["theme"].value_counts(normalize=True).round(3)
            c1, c2 = st.columns(2)
            c1.markdown("**Audience needs (share of comments)**")
            c1.bar_chart(theme_share)
            c2.markdown("**Language mix of comments**")
            c2.bar_chart(fc["language_type"].value_counts(normalize=True).round(3))
            st.markdown("**Which needs appear in which campaign** (share within campaign)")
            st.bar_chart(pd.crosstab(fc["campaign"], fc["theme"], normalize="index").round(3))

            st.subheader("Explore a group of comments")
            names = sorted(fc["cluster_name"].unique())
            pick = st.selectbox("Cluster", names)
            sub = fc[fc["cluster_name"] == pick]
            st.write(f"{len(sub)} comments ({len(sub) / len(fc):.0%} of all comments)")
            if summ is not None:
                row = summ[summ["cluster_name"] == pick]
                if len(row):
                    st.write("Top words:", row.iloc[0]["top_terms"])
            st.dataframe(sub.sort_values("comment_likes", ascending=False)
                         [["comment_original", "language_type", "comment_likes", "campaign"]].head(25),
                         hide_index=True)

    # ---------------- 3. unusual posts ----------------
    with t3:
        st.subheader("Which marketing patterns are unusual?")
        if anom is None:
            st.info("No anomaly file. Run Step 4 (RUN_ANOMALY = True).")
        else:
            a = anom[anom["post_id"].isin(ids)]
            only = st.checkbox("Show only flagged posts", value=True)
            if only:
                a = a[a["anomaly_flag"]]
            st.write(f"{len(a)} posts")
            st.dataframe(a[["title", "campaign", "views", "likes", "comments_count",
                            "engagement_rate", "engagement_z", "reasons", "source_url"]],
                         hide_index=True,
                         column_config={"source_url": st.column_config.LinkColumn("Video")})
            st.caption("Flagged = worth investigating, not necessarily wrong. Open the video and check "
                       "why it differs (viral, ad, reseller channel, comments disabled).")

    # ---------------- 5. recommendations ----------------
    with t4:
        st.subheader("What should the marketing team do next?")
        if recs is None:
            st.info("No recommendations file. Run Step 5 (RUN_RECOMMEND = True).")
        else:
            c1, c2 = st.columns(2)
            areas = sorted(recs["area"].unique())
            sel_area = c1.multiselect("Area", areas, default=areas)
            prios = ["High", "Medium", "Low"]
            sel_prio = c2.multiselect("Priority", prios, default=prios)
            r = recs[recs["area"].isin(sel_area) & recs["priority"].isin(sel_prio)]
            for _, row in r.iterrows():
                st.markdown(f"**[{row['priority']}] {row['area']}**: {row['recommendation']}")
                st.caption(f"Evidence: {row['evidence']}")

    # ---------------- about the data ----------------
    with t5:
        st.subheader("Data provenance and limitations")
        n_real = int((posts["data_source"] == "real").sum()) if "data_source" in posts else len(posts)
        st.write(f"- Source: public YouTube Data API. {n_real} real posts, no simulated records.")
        if "collection_date" in posts:
            st.write(f"- Collected on: {posts['collection_date'].min()} to {posts['collection_date'].max()}")
        st.write(f"- Posts with fewer than {MIN_VIEWS} views are excluded from rate-based analysis.")
        st.markdown(
            "**Limitations**\n"
            "- YouTube only; Instagram, TikTok and Facebook data was not collected.\n"
            "- YouTube gives no public share counts, so shares are treated as 0.\n"
            "- Campaign labels come from the search query used, so they are approximate.\n"
            "- Some Sale/Haul videos are reseller or small-channel content, not official brand posts.\n"
            "- Language detection is keyword-based and can be wrong.\n"
            "- Cluster names are suggested automatically and should be checked against example comments.\n"
            "- No sentiment analysis (this project focuses on audience groups and opportunities)."
        )


# =====================================================================
# RUN: switch stages on/off
# =====================================================================
RUN_COLLECT = False   # already done (posts_real.csv / comments_real.csv exist)
RUN_CLEAN = False     # already done once; set True to redo
RUN_CLUSTER = False   # already done; set True to redo
RUN_ANOMALY = False   # already done; set True to redo
RUN_RECOMMEND = False  # already done; set True to redo

if __name__ == "__main__" and _running_in_streamlit():
    run_dashboard()
elif __name__ == "__main__":
    print(f"Working folder (files are saved here): {_BASE}")
    print("Stages ON:", [n for n, on in [("collect", RUN_COLLECT), ("clean", RUN_CLEAN),
          ("cluster", RUN_CLUSTER), ("anomaly", RUN_ANOMALY), ("recommend", RUN_RECOMMEND)] if on]
          or "NONE (set at least one RUN_... to True)")
    if RUN_COLLECT:
        collect_data()
    if RUN_CLEAN:
        clean_data()
    if RUN_CLUSTER:
        cluster_comments()
    if RUN_ANOMALY:
        detect_anomalies()
    if RUN_RECOMMEND:
        generate_recommendations()
