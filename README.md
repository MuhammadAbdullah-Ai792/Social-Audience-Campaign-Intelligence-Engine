[project_readme.md](https://github.com/user-attachments/files/36931668/project_readme.md)
# Pakistan Social Audience & Campaign Intelligence Engine

A clustering- and anomaly-detection web application that analyzes social media posts and **English, Roman Urdu, and Urdu** comments for Pakistani fashion and e-commerce brands (e.g., 11.11, 12.12, and Eid lawn suit campaigns).

Instead of only labeling comments as positive or negative, this engine groups audience behaviors, detects unusual campaign patterns, and converts those findings into practical marketing decisions.

## 1. The Business Problem

Online brands in Pakistan (such as clothing and perfume retailers) run campaigns across Instagram, TikTok, and Facebook and receive thousands of mixed-language comments, such as:

- *"Price please?"*
- *"Is this available in Karachi?"*
- *"Very beautiful dress!"*
- *"Price bohat zyada hai."*
- *"Delivery kitne din mein hogi?"*
- *"Any discount on this suit?"*
- *"Ordered last week, still waiting."*
- *"Inbox me details send kar dein."*

Marketing teams have engagement numbers, comments, and product info, but lack an automated way to uncover hidden customer needs, spot unusual campaign spikes, and decide what to act on next.

## 2. Five Marketing Questions Answered

1. **Which content attracts attention?** — Compares Reels, product photos, influencer posts, styling videos, sale announcements, and Eid campaigns using likes, comments, shares, and views (where publicly available).
2. **What does the audience want?** — Clusters comments around price, fabric quality, sizing, delivery, discounts, availability, and purchase interest.
3. **Which marketing patterns are unusual?** — Flags posts whose engagement rates or complaint shares differ substantially from comparable posts.
4. **Which audience needs should the brand address?** — Sizes key segments such as discount-focused commenters, delivery-concerned shoppers, and city-availability inquiries.
5. **What should the marketing team do next?** — Generates evidence-based recommendations for content, promotions, customer service, and campaign testing.

## 3. Data Schema

Start with a single product category (e.g., women's lawn suits) and roughly **2,000–5,000** public post records and associated comments for demonstration.

### Table A — Social Media Posts (`posts.csv`)

| Field | Example |
| :--- | :--- |
| `post_id` | `P001` |
| `brand` | `Brand A` |
| `platform` | `Instagram` |
| `campaign` | `Eid Collection` |
| `content_type` | `Reel` |
| `product_category` | `Lawn suit` |
| `likes` | `1,250` |
| `comments_count` | `186` |
| `shares` | `95`|
| `views` | `25,000` |
| `days_since_post` | `5` |

### Table B — Comments (`comments.csv`)

| Field | Example |
| :--- | :--- |
| `post_id` | `P001` |
| `comment_text` | `Price please?` |
| `language_type` | `English / Roman Urdu / Urdu` |
| `topic` | `Price inquiry` |
| `sentiment` | `Neutral` |
| `purchase_intent` | `Possible inquiry` |

*Note: Separate real public observations from simulated or generated records. For research use, track source URL, collection date, provenance, and reuse permissions.*

## 4. Data Sources

- **Pakistani Fashion Brand Research (2026):** *Sentiment Analysis of Social Media Data for Pakistani Fashion Brand Monitoring Using Machine Learning* — 10,602 observations across 17 Pakistani fashion brands and seven platforms. Check the paper and accompanying materials for dataset/code availability before reusing.
- **Pakistan's Largest E-Commerce Dataset (Open Data Pakistan):** ~500,000 historical order records (order status, category, payment method, customer IDs). Useful as supplementary transaction/delivery context, not as a substitute for social media comments.
- **Pakistani Fashion Catalogue (Hugging Face):** 75 product records from five Pakistani retailers with categories and PKR prices. Useful for enriching product context.

## 5. Methodology Pipeline

1. **Ingest & Validate:** Load `posts.csv` and `comments.csv`, attach optional product context, and tag real vs. simulated rows.
2. **Preprocess:** Apply light normalization for English, Urdu, and Roman Urdu spelling variants (avoiding aggressive stemming that distorts Roman Urdu tokens).
3. **Audience Clustering:** Generate multilingual text embeddings and group comments with UMAP + HDBSCAN (with K-Means fallback) to surface core need clusters.
4. **Anomaly Detection:** Flag outlier posts using normalized engagement ratios and complaint-share z-scores / Isolation Forest per `content_type`.
5. **Actionable Recommendations:** Map top segments and anomalies to concrete next steps across Content, Promotions, Customer Service, and Merchandising.



## 6. Compliance & License
For educational and research use.
