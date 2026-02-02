#!/usr/bin/env python
# coding: utf-8

"""
GiveAura AI Gift Recommender - Enhanced with Accurate Occasion Filtering
Version 11.0.0 - Accurate Ranking + Concurrent AI Reasoning
"""

from fastapi import FastAPI, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, Tuple
import pandas as pd
import numpy as np
import json
import re
from functools import lru_cache
import time
from collections import defaultdict
import random
from ast import literal_eval
import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from dotenv import load_dotenv
from supabase import create_client, Client
import os

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY environment variable is required")

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
CATEGORY_MAPPING = {
    'Home & Living': ['Home & Kitchen', 'Outdoor & Garden'],
    'Tech & Electronics': ['Electronics & Gadgets'],
    'Fashion & Jewelry': ['Fashion & Accessories', 'Jewelry', 'Travel & Luggage'],
    'Health & Beauty': ['Beauty & Personal Care', 'Grocery & Gourmet Food', 'Sports & Fitness'],
    'Toys & Games': ['Toys & Games'],
    'Kids & Baby': ['Baby & Kids'],
    'Arts & Crafts': ['Office & School', 'Arts & Crafts'],
}

SUBCATEGORY_TO_MAIN = {}
for main_cat, sub_cats in CATEGORY_MAPPING.items():
    for sub_cat in sub_cats:
        SUBCATEGORY_TO_MAIN[sub_cat] = main_cat

# --------------------------------------------------
# OCCASION MATCHING CONFIGURATION
# --------------------------------------------------

# Comprehensive occasion keywords with scoring weights
OCCASION_KEYWORDS = {
    "valentine's day": {
        "primary": ["valentine", "valentines", "valentine's"],
        "secondary": ["romantic", "romance", "love", "heart", "hearts", "sweetheart"],
        "tertiary": ["couple", "couples", "date night", "boyfriend", "girlfriend", "wife", "husband"],
        "romantic_categories": [
            "jewelry", "necklace", "bracelet", "ring", "earrings",
            "roses", "flower", "flowers", "chocolate", "chocolates",
            "candle", "candles", "perfume", "cologne", "lingerie",
            "teddy bear", "plush", "photo frame", "picture frame",
            "personalized", "engraved", "spa", "bath", "wine", "champagne"
        ],
        "exclude": [
            "tool", "tools", "hardware", "industrial", "automotive",
            "baby", "kid", "children", "toddler", "infant",
            "pet", "dog", "cat", "office supply", "school",
            "sports equipment", "fitness equipment", "toy", "game"
        ],
        "categories_boost": ["fashion & jewelry", "health & beauty", "home & living"],
        "min_score": 60
    },
    "mother's day": {
        "primary": ["mother's day", "mothers day", "mom", "mother", "mum"],
        "secondary": ["maternal", "mommy", "mama"],
        "tertiary": ["parent", "family"],
        "exclude": ["baby", "infant", "toddler", "kid toy"],
        "categories_boost": ["fashion & jewelry", "health & beauty", "home & living"],
        "min_score": 50
    },
    "father's day": {
        "primary": ["father's day", "fathers day", "dad", "father"],
        "secondary": ["paternal", "daddy", "papa"],
        "tertiary": ["parent", "family"],
        "exclude": ["baby", "infant", "toddler", "kid toy"],
        "categories_boost": ["tech & electronics", "home & living"],
        "min_score": 50
    },
    "christmas": {
        "primary": ["christmas", "xmas", "holiday"],
        "secondary": ["festive", "santa", "snowman"],
        "tertiary": ["winter", "seasonal"],
        "exclude": [],
        "categories_boost": [],
        "min_score": 40
    },
    "birthday": {
        "primary": ["birthday", "bday"],
        "secondary": ["celebration", "party"],
        "tertiary": [],
        "exclude": [],
        "categories_boost": [],
        "min_score": 30
    },
    "anniversary": {
        "primary": ["anniversary"],
        "secondary": ["romantic", "couple", "love"],
        "tertiary": ["relationship", "together"],
        "exclude": [],
        "categories_boost": ["fashion & jewelry"],
        "min_score": 50
    },
    "baby shower": {
        "primary": ["baby shower", "new baby", "newborn"],
        "secondary": ["infant", "baby", "pregnancy", "expecting"],
        "tertiary": ["parent to be", "new parent"],
        "exclude": [],
        "categories_boost": ["kids & baby"],
        "min_score": 60
    },
    "graduation": {
        "primary": ["graduation", "graduate"],
        "secondary": ["diploma", "degree"],
        "tertiary": ["student", "college"],
        "exclude": [],
        "categories_boost": ["tech & electronics"],
        "min_score": 40
    },
    "wedding": {
        "primary": ["wedding", "bride", "groom"],
        "secondary": ["marriage", "married"],
        "tertiary": ["couple", "newlywed"],
        "exclude": [],
        "categories_boost": ["home & living", "fashion & jewelry"],
        "min_score": 50
    },
    "thanksgiving": {
        "primary": ["thanksgiving"],
        "secondary": ["harvest", "autumn"],
        "tertiary": ["fall"],
        "exclude": [],
        "categories_boost": ["home & living"],
        "min_score": 40
    }
}

# --------------------------------------------------
# FASTAPI APP
# --------------------------------------------------
app = FastAPI(
    title="GiveAura AI Gift Recommender - V11",
    description="Backend with accurate ranking and concurrent AI reasoning",
    version="11.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# GLOBAL CACHES
# --------------------------------------------------
EMBEDDING_CACHE = {}
EMBEDDING_CACHE_MAX_SIZE = 1000
RECOMMENDATION_CACHE = {}
RECOMMENDATION_CACHE_MAX_SIZE = 500
REASONING_CACHE = {}
REASONING_CACHE_MAX_SIZE = 2000
OCCASION_PRODUCTS_CACHE = {}

# --------------------------------------------------
# SUPABASE CONNECTION
# --------------------------------------------------
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_KEY")

if not SUPABASE_URL or not SUPABASE_KEY:
    raise ValueError("SUPABASE_URL and SUPABASE_KEY environment variables are required")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

print("🔄 Loading products from Supabase...")
start_load = time.time()

# Fetch all products from Supabase
response = supabase.table('products').select('*').execute()
products_data = response.data

print(f"✅ Loaded {len(products_data)} products from Supabase in {time.time() - start_load:.2f}s")

# Convert to DataFrame for compatibility
df_products = pd.DataFrame(products_data).fillna("")


def safe_to_list(x):
    """Convert various formats to list"""
    if x is None:
        return []
    if isinstance(x, (np.ndarray, pd.Series)):
        return x.tolist() if len(x) > 0 else []
    if isinstance(x, list):
        return x
    try:
        if pd.isna(x):
            return []
    except (TypeError, ValueError):
        pass
    x_str = str(x).strip()
    if x_str == "" or x_str.lower() in ["nan", "none", "null"]:
        return []
    if x_str.startswith("[") and x_str.endswith("]"):
        try:
            result = literal_eval(x_str)
            if isinstance(result, list):
                return result
        except:
            pass
    parts = [p.strip() for p in x_str.split(",") if p.strip()]
    return parts


def normalize_product(row):
    """Return product in consistent format from Supabase data with complete information"""
    if isinstance(row, dict):
        data = row
    else:
        data = row.to_dict() if hasattr(row, 'to_dict') else dict(row)

    # Handle gift_attributes JSON field
    gift_attrs = data.get("gift_attributes", {})
    if isinstance(gift_attrs, str):
        try:
            gift_attrs = json.loads(gift_attrs)
        except:
            gift_attrs = {}

    # Extract predicted fields from gift_attributes
    predicted_occasions = []
    predicted_gender = []
    predicted_relationships = []
    predicted_age_groups = []
    predicted_personality = []

    if gift_attrs:
        # Occasions from gift_attributes.occasion
        occasion_data = gift_attrs.get("occasion", {})
        if occasion_data:
            primary_type = occasion_data.get("primary_type", "")
            if primary_type:
                predicted_occasions.append(primary_type)

        # Gender from recipient_profile
        recipient_profile = gift_attrs.get("recipient_profile", {})
        if recipient_profile:
            # Age ranges
            age_ranges = recipient_profile.get("age_ranges", [])
            if age_ranges:
                predicted_age_groups.extend(age_ranges)

        # Relationships from relationship_context
        relationship_context = gift_attrs.get("relationship_context", {})
        if relationship_context:
            rel_types = relationship_context.get("suitable_relationship_types", [])
            if rel_types:
                predicted_relationships.extend(rel_types)

        # Personality from personality
        personality_data = gift_attrs.get("personality", {})
        if personality_data:
            traits = personality_data.get("traits", [])
            if traits:
                predicted_personality.extend(traits)

    # Also use gift_recipients and gift_occasions if available
    gift_recipients = safe_to_list(data.get("gift_recipients", []))
    gift_occasions = safe_to_list(data.get("gift_occasions", []))

    if gift_recipients:
        predicted_gender.extend(gift_recipients)
    if gift_occasions:
        predicted_occasions.extend(gift_occasions)

    # Get category
    main_category = data.get("main_category", "Other")

    # Build title from available fields
    title = data.get("title", "")
    short_title = data.get("short_title", title[:100] if title else "")

    # Get images
    image_urls = []
    if data.get("image_url"):
        image_urls.append(data.get("image_url"))
    if data.get("variant_images"):
        variant_imgs = safe_to_list(data.get("variant_images"))
        image_urls.extend(variant_imgs)

    # Get tags
    tags = safe_to_list(data.get("tags", []))
    if not tags and data.get("gift_tags"):
        tags = safe_to_list(data.get("gift_tags", []))

    # Get categories
    categories = data.get("categories", "")
    if isinstance(categories, list):
        categories = ", ".join(categories)

    # Extract price information
    price = data.get("price_amount", None)
    price_currency = data.get("price_currency", "USD")
    list_price = data.get("list_price", None)
    savings_amount = data.get("savings_amount", None)
    savings_percentage = data.get("savings_percentage", None)

    # Format price for display
    price_display = None
    if price:
        try:
            price_float = float(price)
            price_display = f"${price_float:.2f}"
        except:
            price_display = str(price) if price else None

    # Get brand
    brand = data.get("brand", "")

    # Get features
    features = safe_to_list(data.get("features", []))

    # Get description
    description = data.get("description", "")
    ai_summary = data.get("ai_summary", "")
    clean_description = description or ai_summary

    return {
        "asin": data.get("asin", ""),
        "short_title": short_title,
        "title": title,
        "category": categories,
        "affiliate_url": data.get("affiliate_url",
                                  f"https://www.amazon.com/dp/{data.get('asin', '')}?tag=surpriseai01-20"),
        "tags": tags,
        "image_urls": image_urls,
        "clean_category": categories,
        "main_category": main_category,
        "ai_summary": ai_summary,
        "clean_description": clean_description,
        "description": description,
        "brand": brand,
        "features": features,
        "predicted_occasions": list(set(predicted_occasions)),
        "predicted_gender": list(set(predicted_gender)),
        "predicted_relationships": list(set(predicted_relationships)),
        "predicted_age_groups": list(set(predicted_age_groups)),
        "predicted_personality": list(set(predicted_personality)),
        # Price information
        "price": price,
        "price_display": price_display,
        "price_currency": price_currency,
        "list_price": list_price,
        "savings_amount": savings_amount,
        "savings_percentage": savings_percentage,
        # Additional details
        "availability": data.get("availability", ""),
        "condition": data.get("condition", ""),
        "merchant_name": data.get("merchant_name", ""),
        "review_count": data.get("review_count", None),
        "star_rating": data.get("star_rating", None),
    }


multivalued_cols = [
    "predicted_occasions", "predicted_gender", "predicted_relationships",
    "predicted_age_groups", "predicted_personality", "tags", "image_urls",
]

for col in multivalued_cols:
    if col in df_products.columns:
        df_products[col] = df_products[col].apply(safe_to_list)

ALL_PRODUCTS_RAW = df_products.to_dict(orient="records")
ALL_PRODUCTS = [normalize_product(p) for p in ALL_PRODUCTS_RAW]
titles = [p["title"] for p in ALL_PRODUCTS]


# --------------------------------------------------
# OCCASION-BASED FILTERING FUNCTIONS
# --------------------------------------------------

def calculate_occasion_score(product: Dict[str, Any], occasion: str) -> Tuple[float, Dict[str, Any]]:
    """
    Calculate how well a product matches a specific occasion.
    Returns (score, details_dict) where score is 0-100
    """
    occasion_lower = occasion.lower()

    if occasion_lower not in OCCASION_KEYWORDS:
        return 0, {"reason": "Unknown occasion"}

    config = OCCASION_KEYWORDS[occasion_lower]
    score = 0
    score_breakdown = {
        "primary_match": 0,
        "secondary_match": 0,
        "tertiary_match": 0,
        "category_match": 0,
        "exclude_penalty": 0,
        "occasion_field_match": 0
    }

    # Prepare searchable text
    title = (product.get("title", "") or "").lower()
    description = (product.get("clean_description", "") or "").lower()
    brand = (product.get("brand", "") or "").lower()
    tags = " ".join(product.get("tags", [])).lower()
    features = " ".join(product.get("features", [])).lower()
    main_category = (product.get("main_category", "") or "").lower()
    occasions_list = [o.lower() for o in product.get("predicted_occasions", [])]

    # Combined searchable text
    searchable = f"{title} {description} {brand} {tags} {features}"

    # 1. Check predicted_occasions field (highest priority - 40 points)
    occasion_keywords_to_check = config["primary"] + config["secondary"]
    for occ in occasions_list:
        for keyword in occasion_keywords_to_check:
            if keyword in occ:
                score_breakdown["occasion_field_match"] = 40
                score += 40
                break
        if score_breakdown["occasion_field_match"] > 0:
            break

    # 2. Primary keywords (30 points each, max 30)
    for keyword in config["primary"]:
        if keyword in title or keyword in description:
            score_breakdown["primary_match"] = 30
            score += 30
            break

    # 3. Secondary keywords (20 points)
    secondary_found = 0
    for keyword in config["secondary"]:
        if keyword in searchable:
            secondary_found += 1
    if secondary_found > 0:
        score_breakdown["secondary_match"] = min(20, secondary_found * 7)
        score += score_breakdown["secondary_match"]

    # 4. Tertiary keywords (10 points)
    tertiary_found = 0
    for keyword in config["tertiary"]:
        if keyword in searchable:
            tertiary_found += 1
    if tertiary_found > 0:
        score_breakdown["tertiary_match"] = min(10, tertiary_found * 5)
        score += score_breakdown["tertiary_match"]

    # 5. Romantic/Special categories for specific occasions (15 points)
    if "romantic_categories" in config:
        for cat_keyword in config["romantic_categories"]:
            if cat_keyword in searchable:
                score_breakdown["category_match"] = 15
                score += 15
                break

    # 6. Category boost (10 points)
    if config.get("categories_boost"):
        for boost_cat in config["categories_boost"]:
            if boost_cat in main_category:
                if score_breakdown["category_match"] == 0:
                    score_breakdown["category_match"] = 10
                    score += 10
                break

    # 7. Exclude keywords (heavy penalty -40 points)
    for exclude_keyword in config["exclude"]:
        if exclude_keyword in title or exclude_keyword in main_category:
            score_breakdown["exclude_penalty"] = -40
            score -= 40
            break

    # Ensure score is between 0 and 100
    score = max(0, min(100, score))

    return score, score_breakdown


def filter_products_by_occasion(occasion: str, min_score: int = None) -> List[Dict[str, Any]]:
    """
    Filter and rank products by occasion with scoring.
    Returns products sorted by relevance score.
    """
    occasion_lower = occasion.lower()

    # Check cache
    cache_key = f"{occasion_lower}_{min_score}"
    if cache_key in OCCASION_PRODUCTS_CACHE:
        return OCCASION_PRODUCTS_CACHE[cache_key]

    if occasion_lower not in OCCASION_KEYWORDS:
        return []

    config = OCCASION_KEYWORDS[occasion_lower]
    if min_score is None:
        min_score = config["min_score"]

    # Score all products
    scored_products = []
    for product in ALL_PRODUCTS:
        score, breakdown = calculate_occasion_score(product, occasion)

        if score >= min_score:
            product_copy = product.copy()
            product_copy["occasion_score"] = score
            product_copy["occasion_score_breakdown"] = breakdown
            scored_products.append(product_copy)

    # Sort by score (descending)
    scored_products.sort(key=lambda x: x["occasion_score"], reverse=True)

    # Cache the results
    OCCASION_PRODUCTS_CACHE[cache_key] = scored_products

    return scored_products


# --------------------------------------------------
# Pydantic Schemas
# --------------------------------------------------
class RecommendRequest(BaseModel):
    query: str
    occasions: Optional[List[str]] = []
    gender: Optional[List[str]] = []
    relationships: Optional[List[str]] = []
    age_groups: Optional[List[str]] = []
    personality: Optional[List[str]] = []
    top_k: int = 25
    use_ai: bool = True


class SimilarProductsRequest(BaseModel):
    wishlist_asins: List[str]
    exclude_asins: Optional[List[str]] = []
    top_k: int = 8


class OccasionFilterRequest(BaseModel):
    occasion: str
    min_score: Optional[int] = None
    limit: Optional[int] = None


# --------------------------------------------------
# SMART EMBEDDING MANAGEMENT
# --------------------------------------------------
client = OpenAI()
EMBED_MODEL = "text-embedding-3-large"


def get_cache_key(text: str) -> str:
    """Generate cache key for text"""
    return hashlib.md5(text.encode()).hexdigest()


def get_cached_embedding(text: str) -> Optional[np.ndarray]:
    """Get embedding from cache"""
    cache_key = get_cache_key(text)
    return EMBEDDING_CACHE.get(cache_key)


def cache_embedding(text: str, embedding: np.ndarray):
    """Cache embedding with LRU-style management"""
    global EMBEDDING_CACHE
    cache_key = get_cache_key(text)

    if len(EMBEDDING_CACHE) >= EMBEDDING_CACHE_MAX_SIZE:
        keys_to_remove = random.sample(list(EMBEDDING_CACHE.keys()),
                                       len(EMBEDDING_CACHE) // 5)
        for key in keys_to_remove:
            del EMBEDDING_CACHE[key]

    EMBEDDING_CACHE[cache_key] = embedding


def embed_texts_batch(texts: List[str]) -> np.ndarray:
    """Batch embed multiple texts"""
    res = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return np.array([d.embedding for d in res.data])


def embed_query_smart(text: str) -> np.ndarray:
    """Smart embedding with caching"""
    cached = get_cached_embedding(text)
    if cached is not None:
        return cached

    res = client.embeddings.create(model=EMBED_MODEL, input=text)
    embedding = np.array(res.data[0].embedding)
    cache_embedding(text, embedding)
    return embedding


# Compute product embeddings at startup
print("🔄 Computing product embeddings...")
start_time = time.time()
PRODUCT_EMB = embed_texts_batch(titles)
print(f"✅ Embeddings computed in {time.time() - start_time:.2f}s")

# Pre-compute occasion products
print("🔄 Pre-computing occasion-based products...")
start_time = time.time()
for occasion in OCCASION_KEYWORDS.keys():
    filter_products_by_occasion(occasion)
print(f"✅ Occasion products cached in {time.time() - start_time:.2f}s")

# --------------------------------------------------
# SEARCH INFRASTRUCTURE
# --------------------------------------------------
print("🔄 Building search indices...")

searchable_text = []
for p in ALL_PRODUCTS:
    text = (
            p["short_title"].lower() + " " +
            p["title"].lower() + " " +
            p["clean_category"].lower() + " " +
            p["brand"].lower() + " " +
            " ".join(p["tags"]).lower()
    )
    searchable_text.append(text)

tokenized_corpus = [text.split() for text in searchable_text]
bm25 = BM25Okapi(tokenized_corpus)

tfidf_vectorizer = TfidfVectorizer(
    max_features=5000, ngram_range=(1, 2),
    min_df=1, max_df=0.8, stop_words='english'
)
tfidf_matrix = tfidf_vectorizer.fit_transform(searchable_text)

print("✅ Search indices built")


# --------------------------------------------------
# IMPROVED RANKING FUNCTION
# --------------------------------------------------

def rank_products_intelligent(
        query: str,
        user_occasions: List[str] = [],
        user_gender: List[str] = [],
        user_relationships: List[str] = [],
        user_age_groups: List[str] = [],
        user_personality: List[str] = [],
        top_k: int = 25,
        use_ai: bool = True
) -> List[Tuple[Dict[str, Any], Dict[str, float]]]:
    """
    Intelligent product ranking with accurate scoring and filtering
    Returns: List of (product, scores_dict) tuples
    """

    # 1. Get semantic similarity scores
    query_embedding = embed_query_smart(query)
    semantic_scores = cosine_similarity([query_embedding], PRODUCT_EMB)[0]

    # 2. Get keyword matching scores
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    query_vec = tfidf_vectorizer.transform([query.lower()])
    tfidf_scores = cosine_similarity(query_vec, tfidf_matrix)[0]

    # Normalize keyword scores
    keyword_scores = 0.6 * bm25_scores + 0.4 * tfidf_scores
    if keyword_scores.max() > 0:
        keyword_scores = keyword_scores / keyword_scores.max()

    # 3. Define conflicting relationships to filter out
    relationship_conflicts = {
        'Dad': ['grandpa', 'grandma', 'grandson', 'granddaughter', 'mom', 'mother', 'sister', 'daughter'],
        'Mom': ['grandpa', 'grandma', 'grandson', 'granddaughter', 'dad', 'father', 'brother', 'son'],
        'Grandpa': ['dad', 'father', 'uncle', 'brother', 'son', 'mom', 'mother', 'sister', 'daughter'],
        'Grandma': ['mom', 'mother', 'aunt', 'sister', 'daughter', 'dad', 'father', 'brother', 'son'],
        'Son': ['dad', 'father', 'grandpa', 'uncle', 'brother', 'husband', 'boyfriend'],
        'Daughter': ['mom', 'mother', 'grandma', 'aunt', 'sister', 'wife', 'girlfriend'],
        'Brother': ['dad', 'father', 'son', 'grandpa', 'uncle', 'husband', 'boyfriend'],
        'Sister': ['mom', 'mother', 'daughter', 'grandma', 'aunt', 'wife', 'girlfriend'],
        'Husband': ['dad', 'father', 'son', 'brother', 'grandpa', 'boyfriend'],
        'Wife': ['mom', 'mother', 'daughter', 'sister', 'grandma', 'girlfriend'],
        'Boyfriend': ['dad', 'father', 'son', 'brother', 'grandpa', 'husband'],
        'Girlfriend': ['mom', 'mother', 'daughter', 'sister', 'grandma', 'wife'],
    }

    # 4. Calculate attribute match scores
    all_scored_products = []

    for idx, product in enumerate(ALL_PRODUCTS):
        scores = {
            'semantic': float(semantic_scores[idx]),
            'keyword': float(keyword_scores[idx]),
            'occasion': 0.0,
            'relationship': 0.0,
            'age_group': 0.0,
            'personality': 0.0,
            'gender': 0.0
        }

        # Check for relationship conflicts (heavy penalty)
        should_exclude = False
        if user_relationships:
            product_title_lower = product.get('title', '').lower()
            product_desc_lower = product.get('clean_description', '').lower()
            product_text = f"{product_title_lower} {product_desc_lower}"

            for selected_rel in user_relationships:
                if selected_rel in relationship_conflicts:
                    conflict_terms = relationship_conflicts[selected_rel]
                    # Check if any conflicting relationship appears in product
                    for conflict in conflict_terms:
                        if conflict in product_text:
                            # Apply heavy penalty instead of excluding
                            scores['relationship'] = -2.0  # Heavy negative score
                            should_exclude = True
                            break
                if should_exclude:
                    break

        # If not excluded by conflict, calculate normal scores
        if not should_exclude:
            # Occasion matching (most important)
            if user_occasions:
                occasion_match_score = 0
                for occasion in user_occasions:
                    occ_score, _ = calculate_occasion_score(product, occasion)
                    occasion_match_score = max(occasion_match_score, occ_score / 100.0)
                scores['occasion'] = occasion_match_score

            # Relationship matching with positive reinforcement
            if user_relationships:
                prod_relationships = [r.lower() for r in product.get('predicted_relationships', [])]
                user_rels_lower = [r.lower() for r in user_relationships]

                # Check for exact matches
                exact_matches = sum(1 for r in user_rels_lower if r in prod_relationships)

                # Also check title and description for relationship keywords
                product_title_lower = product.get('title', '').lower()
                title_matches = sum(1 for r in user_rels_lower if r in product_title_lower)

                total_matches = exact_matches + (title_matches * 0.5)

                if total_matches > 0:
                    scores['relationship'] = min(1.0, total_matches / len(user_relationships))
                else:
                    # Small penalty if no match
                    scores['relationship'] = 0.0

            # Age group matching
            if user_age_groups:
                prod_ages = [a.lower() for a in product.get('predicted_age_groups', [])]
                user_ages_lower = [a.lower() for a in user_age_groups]
                matches = sum(1 for a in user_ages_lower if a in prod_ages)
                scores['age_group'] = min(1.0, matches / len(user_age_groups)) if user_age_groups else 0

            # Personality matching
            if user_personality:
                prod_personality = [p.lower() for p in product.get('predicted_personality', [])]
                user_pers_lower = [p.lower() for p in user_personality]
                matches = sum(1 for p in user_pers_lower if p in prod_personality)
                scores['personality'] = min(1.0, matches / len(user_personality)) if user_personality else 0

            # Gender matching
            if user_gender:
                prod_gender = [g.lower() for g in product.get('predicted_gender', [])]
                user_gender_lower = [g.lower() for g in user_gender]
                matches = sum(1 for g in user_gender_lower if g in prod_gender)
                scores['gender'] = min(1.0, matches / len(user_gender)) if user_gender else 0

        # Calculate weighted final score
        # If relationship score is negative, severely reduce final score
        if scores['relationship'] < 0:
            final_score = 0.05  # Very low score for conflicting relationships
        else:
            final_score = (
                    0.25 * scores['semantic'] +  # Semantic understanding
                    0.15 * scores['keyword'] +  # Keyword matching
                    0.30 * scores['occasion'] +  # Occasion match (highest weight)
                    0.15 * scores['relationship'] +  # Relationship match
                    0.07 * scores['age_group'] +  # Age group match
                    0.05 * scores['personality'] +  # Personality match
                    0.03 * scores['gender']  # Gender match
            )

        scores['final'] = final_score
        all_scored_products.append((product, scores))

    # Sort by final score
    all_scored_products.sort(key=lambda x: x[1]['final'], reverse=True)

    # Filter out products with very low scores (likely conflicts)
    filtered_products = [(p, s) for p, s in all_scored_products if s['final'] > 0.1]

    # Return top K from filtered results
    return filtered_products[:top_k]


# --------------------------------------------------
# CONCURRENT AI REASONING GENERATION
# --------------------------------------------------

def generate_reasoning_for_product(
        product: Dict[str, Any],
        search_query: str,
        occasions: List[str],
        relationships: List[str],
        personality: List[str],
        age_groups: List[str],
        scores: Dict[str, float]
) -> str:
    """
    Generate a concise 7-word reasoning using GPT-4o-mini with full context
    """
    # Check cache first
    cache_key = f"{product['asin']}_{hashlib.md5(search_query.encode()).hexdigest()}"
    if cache_key in REASONING_CACHE:
        return REASONING_CACHE[cache_key]

    # Build detailed context
    product_title = product.get('short_title', product.get('title', ''))[:100]
    product_desc = product.get('ai_summary', product.get('description', ''))[:200]

    # Build recipient context
    recipient_context = []
    if relationships:
        recipient_context.append(f"Recipient: {', '.join(relationships)}")
    if age_groups:
        recipient_context.append(f"Age: {', '.join(age_groups)}")
    if personality:
        recipient_context.append(f"Personality: {', '.join(personality[:2])}")

    recipient_info = " | ".join(recipient_context) if recipient_context else "General recipient"

    # Occasion context
    occasion_info = f"Occasion: {', '.join(occasions)}" if occasions else "Any occasion"

    # Identify why this is a good match based on scores
    match_reasons = []
    if scores.get('occasion', 0) > 0.6:
        match_reasons.append(f"occasion ({int(scores['occasion'] * 100)}%)")
    if scores.get('relationship', 0) > 0.6:
        match_reasons.append(f"recipient ({int(scores['relationship'] * 100)}%)")
    if scores.get('personality', 0) > 0.5:
        match_reasons.append(f"interests ({int(scores['personality'] * 100)}%)")

    match_info = f"Strong matches: {', '.join(match_reasons)}" if match_reasons else "Good general fit"

    prompt = f"""You are a gift recommendation expert. Generate EXACTLY 7 words explaining why this product matches the search.

USER'S SEARCH QUERY: "{search_query}"

PRODUCT DETAILS:
- Title: {product_title}
- Description: {product_desc}

RECIPIENT INFO:
{recipient_info}

{occasion_info}

MATCH ANALYSIS:
{match_info}

CRITICAL REQUIREMENTS:
1. Output EXACTLY 7 words - no more, no less
2. Focus on WHY this matches their specific search
3. Reference the recipient type (dad/grandpa/mom/etc) accurately
4. Mention key product benefits that match the query
5. Be specific and personalized to THIS search
6. Use warm, gift-giving language

GOOD EXAMPLES (exactly 7 words each):
- "Perfect tech gadget for your professional dad"
- "Luxury gift celebrating your amazing adventurous mother"
- "Thoughtful present grandpa will use and cherish"
- "Romantic surprise she'll absolutely love and treasure"
- "Fun gaming gift for your tech-savvy teen"

Your 7-word gift explanation:"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are a gift recommendation expert. You ALWAYS generate exactly 7 words that explain why a product matches a user's gift search. Be specific, accurate, and personalized."
                },
                {"role": "user", "content": prompt}
            ],
            max_tokens=40,
            temperature=0.7
        )

        reasoning = response.choices[0].message.content.strip()

        # Clean up any quotes or extra formatting
        reasoning = reasoning.strip('"\'')

        # Ensure it's exactly or close to 7 words
        words = reasoning.split()
        if len(words) > 9:
            # If too long, take first 7 words
            reasoning = ' '.join(words[:7])
        elif len(words) < 5:
            # If too short, use fallback
            reasoning = "Perfect gift matching your specific search criteria"

        # Cache it
        if len(REASONING_CACHE) < REASONING_CACHE_MAX_SIZE:
            REASONING_CACHE[cache_key] = reasoning

        return reasoning

    except Exception as e:
        print(f"Error generating reasoning: {e}")
        # Fallback based on context
        if relationships:
            return f"Thoughtful gift perfect for your {relationships[0].lower()}"
        elif occasions:
            return f"Perfect gift for {occasions[0]} celebration"
        return "Great gift matching your search criteria"


def generate_all_reasoning_concurrent(
        products_with_scores: List[Tuple[Dict[str, Any], Dict[str, float]]],
        search_query: str,
        occasions: List[str],
        relationships: List[str],
        personality: List[str],
        age_groups: List[str],
        max_workers: int = 10
) -> List[Dict[str, Any]]:
    """
    Generate reasoning for all products concurrently for faster results
    """
    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all reasoning generation tasks
        future_to_product = {}
        for product, scores in products_with_scores:
            future = executor.submit(
                generate_reasoning_for_product,
                product,
                search_query,
                occasions,
                relationships,
                personality,
                age_groups,
                scores
            )
            future_to_product[future] = (product, scores)

        # Collect results as they complete
        for future in as_completed(future_to_product):
            product, scores = future_to_product[future]
            try:
                reasoning = future.result()
                product_copy = product.copy()
                product_copy['recommendation_reason'] = reasoning
                product_copy['match_scores'] = scores
                results.append(product_copy)
            except Exception as e:
                print(f"Error in concurrent reasoning generation: {e}")
                product_copy = product.copy()
                # Fallback reasoning based on relationship
                if relationships:
                    product_copy['recommendation_reason'] = f"Great gift for your {relationships[0].lower()}"
                else:
                    product_copy['recommendation_reason'] = "Perfect gift for this occasion"
                product_copy['match_scores'] = scores
                results.append(product_copy)

    # Re-sort by final score to maintain order
    results.sort(key=lambda x: x['match_scores']['final'], reverse=True)

    return results


# --------------------------------------------------
# SEMANTIC SEARCH HELPERS
# --------------------------------------------------

def generate_search_suggestions(query: str, limit: int = 5) -> List[str]:
    """Generate contextual search suggestions based on query"""
    query_lower = query.lower().strip()

    # Common search patterns
    common_queries = [
        "gifts for her", "gifts for him", "gifts for kids", "gifts for teens",
        "birthday gifts", "anniversary gifts", "wedding gifts", "graduation gifts",
        "christmas gifts", "valentine's day gifts", "mother's day gifts", "father's day gifts",
        "tech gifts", "home decor", "jewelry", "toys", "books", "games",
        "kitchen gadgets", "beauty products", "sports equipment", "art supplies",
        "personalized gifts", "luxury gifts", "affordable gifts", "unique gifts",
        "gift baskets", "subscription boxes", "experience gifts", "handmade gifts",
        "romantic gifts", "funny gifts", "practical gifts", "creative gifts",
        "gifts under $25", "gifts under $50", "gifts under $100",
        "gifts for wife", "gifts for husband", "gifts for mom", "gifts for dad",
        "gifts for girlfriend", "gifts for boyfriend", "gifts for best friend",
        "gifts for coworker", "gifts for teacher", "gifts for boss"
    ]

    suggestions = []

    # Find suggestions that contain the query or are contextually related
    for suggestion in common_queries:
        if query_lower in suggestion.lower() and suggestion.lower() != query_lower:
            suggestions.append(suggestion)
            if len(suggestions) >= limit:
                break

    # If we need more suggestions, find partial matches
    if len(suggestions) < limit:
        query_words = query_lower.split()
        for suggestion in common_queries:
            if suggestion in suggestions:
                continue
            suggestion_words = suggestion.lower().split()
            # Check if any query word is in the suggestion
            if any(word in suggestion_words for word in query_words):
                suggestions.append(suggestion)
                if len(suggestions) >= limit:
                    break

    return suggestions[:limit]


def semantic_search(query: str, min_similarity: float = 0.0) -> List[Dict[str, Any]]:
    """
    Perform semantic search using embeddings
    Returns all products with their similarity scores, sorted by relevance
    """
    # Get query embedding
    query_embedding = embed_query_smart(query)

    # Compute cosine similarity with all products
    similarities = cosine_similarity([query_embedding], PRODUCT_EMB)[0]

    # Create results with similarity scores
    results = []
    for idx, (product, similarity) in enumerate(zip(ALL_PRODUCTS, similarities)):
        if similarity >= min_similarity:
            product_copy = product.copy()
            product_copy['similarity_score'] = float(similarity)
            product_copy['relevance_score'] = float(similarity)
            results.append(product_copy)

    # Sort by similarity (highest first)
    results.sort(key=lambda x: x['similarity_score'], reverse=True)

    return results


def hybrid_search(query: str,
                  semantic_weight: float = 0.7,
                  keyword_weight: float = 0.3,
                  min_score: float = 0.0) -> List[Dict[str, Any]]:
    """
    Hybrid search combining semantic similarity and keyword matching
    """
    query_lower = query.lower().strip()

    # Semantic search
    query_embedding = embed_query_smart(query)
    semantic_scores = cosine_similarity([query_embedding], PRODUCT_EMB)[0]

    # Keyword search (BM25 + TF-IDF)
    tokenized_query = query_lower.split()
    bm25_scores = bm25.get_scores(tokenized_query)
    query_vec = tfidf_vectorizer.transform([query_lower])
    tfidf_scores = cosine_similarity(query_vec, tfidf_matrix)[0]

    # Normalize keyword scores to 0-1 range
    keyword_scores = 0.6 * bm25_scores + 0.4 * tfidf_scores
    if keyword_scores.max() > 0:
        keyword_scores = keyword_scores / keyword_scores.max()

    # Combine scores
    combined_scores = (semantic_weight * semantic_scores +
                       keyword_weight * keyword_scores)

    # Create results
    results = []
    for idx, (product, score) in enumerate(zip(ALL_PRODUCTS, combined_scores)):
        if score >= min_score:
            product_copy = product.copy()
            product_copy['similarity_score'] = float(semantic_scores[idx])
            product_copy['keyword_score'] = float(keyword_scores[idx])
            product_copy['relevance_score'] = float(score)
            results.append(product_copy)

    # Sort by combined score
    results.sort(key=lambda x: x['relevance_score'], reverse=True)

    return results


# --------------------------------------------------
# ENDPOINTS
# --------------------------------------------------

@app.get("/api/search")
def search_products(
        query: str,
        limit: int = None,
        search_mode: str = "hybrid",
        min_similarity: float = 0.1
):
    """Enhanced search endpoint with semantic similarity"""
    if not query or len(query.strip()) < 1:
        return {"suggestions": [], "results": [], "total_results": 0}

    suggestions = generate_search_suggestions(query, limit=8)

    if search_mode == "semantic":
        results = semantic_search(query, min_similarity=min_similarity)
    elif search_mode == "keyword":
        query_lower = query.lower().strip()
        tokenized_query = query_lower.split()
        bm25_scores = bm25.get_scores(tokenized_query)
        query_vec = tfidf_vectorizer.transform([query_lower])
        tfidf_scores = cosine_similarity(query_vec, tfidf_matrix)[0]
        combined_scores = 0.6 * bm25_scores + 0.4 * tfidf_scores

        results = []
        for idx, (product, score) in enumerate(zip(ALL_PRODUCTS, combined_scores)):
            if score >= min_similarity:
                product_copy = product.copy()
                product_copy['relevance_score'] = float(score)
                results.append(product_copy)
        results.sort(key=lambda x: x['relevance_score'], reverse=True)
    else:
        results = hybrid_search(query, min_score=min_similarity)

    if limit:
        results = results[:limit]

    return {
        "suggestions": suggestions,
        "results": results,
        "total_results": len(results),
        "search_mode": search_mode,
        "query": query
    }


@app.get("/api/occasions")
def get_available_occasions():
    """Get list of all available occasions"""
    occasions_info = []
    for occasion, config in OCCASION_KEYWORDS.items():
        product_count = len(filter_products_by_occasion(occasion))
        occasions_info.append({
            "name": occasion,
            "display_name": occasion.title(),
            "min_score": config["min_score"],
            "product_count": product_count
        })
    return {"occasions": occasions_info}


@app.post("/api/filter/occasion")
def filter_by_occasion(request: OccasionFilterRequest):
    """Filter products by specific occasion"""
    products = filter_products_by_occasion(request.occasion, request.min_score)

    if request.limit:
        products = products[:request.limit]

    return {
        "occasion": request.occasion,
        "total_results": len(products),
        "min_score": request.min_score or OCCASION_KEYWORDS.get(request.occasion.lower(), {}).get("min_score", 50),
        "products": products
    }


@app.get("/api/filter/occasion/{occasion}")
def get_occasion_products(occasion: str, min_score: int = None, limit: int = None):
    """GET endpoint for occasion filtering"""
    products = filter_products_by_occasion(occasion, min_score)

    if limit:
        products = products[:limit]

    return {
        "occasion": occasion,
        "total_results": len(products),
        "min_score": min_score or OCCASION_KEYWORDS.get(occasion.lower(), {}).get("min_score", 50),
        "products": products
    }


@app.get("/products/all")
def get_all_products():
    """Return all products with complete information"""
    return ALL_PRODUCTS


@app.post("/recommend/similar")
def recommend_similar(req: SimilarProductsRequest):
    """AI-powered similar products"""
    if not req.wishlist_asins:
        return {"recommendations": []}

    wishlist_indices = []
    for idx, product in enumerate(ALL_PRODUCTS):
        if product['asin'] in req.wishlist_asins:
            wishlist_indices.append(idx)

    if not wishlist_indices:
        return {"recommendations": []}

    wishlist_embeddings = PRODUCT_EMB[wishlist_indices]
    user_preference_embedding = np.mean(wishlist_embeddings, axis=0)
    similarities = cosine_similarity([user_preference_embedding], PRODUCT_EMB)[0]

    exclude_set = set(req.exclude_asins) if req.exclude_asins else set()
    exclude_set.update(req.wishlist_asins)

    candidates = []
    for idx, (product, sim_score) in enumerate(zip(ALL_PRODUCTS, similarities)):
        if product['asin'] in exclude_set:
            continue
        candidates.append({
            'product': product,
            'similarity_score': float(sim_score)
        })

    candidates.sort(key=lambda x: x['similarity_score'], reverse=True)

    recommendations = []
    for candidate in candidates[:req.top_k]:
        product = candidate['product'].copy()
        product['similarity_score'] = candidate['similarity_score']
        recommendations.append(product)

    return {"recommendations": recommendations}


@app.get("/products/{asin}/similar")
def get_similar_to_product(asin: str, top_k: int = 6):
    """Get similar products"""
    product_idx = None
    for idx, product in enumerate(ALL_PRODUCTS):
        if product['asin'] == asin:
            product_idx = idx
            break

    if product_idx is None:
        return {"recommendations": []}

    product_embedding = PRODUCT_EMB[product_idx]
    similarities = cosine_similarity([product_embedding], PRODUCT_EMB)[0]

    candidates = []
    for idx, (product, sim_score) in enumerate(zip(ALL_PRODUCTS, similarities)):
        if product['asin'] == asin:
            continue
        candidates.append({
            'product': product,
            'similarity_score': float(sim_score)
        })

    candidates.sort(key=lambda x: x['similarity_score'], reverse=True)

    recommendations = []
    for candidate in candidates[:top_k]:
        product = candidate['product'].copy()
        product['similarity_score'] = candidate['similarity_score']
        recommendations.append(product)

    return {"recommendations": recommendations}


@app.post("/recommend")
def recommend(req: RecommendRequest):
    """
    Intelligent AI-powered recommendation endpoint with concurrent reasoning generation
    """
    start_time = time.time()

    # Get ranked products
    products_with_scores = rank_products_intelligent(
        query=req.query,
        user_occasions=req.occasions or [],
        user_gender=req.gender or [],
        user_relationships=req.relationships or [],
        user_age_groups=req.age_groups or [],
        user_personality=req.personality or [],
        top_k=req.top_k,
        use_ai=req.use_ai
    )

    # Generate reasoning concurrently if AI is enabled
    if req.use_ai:
        enhanced_results = generate_all_reasoning_concurrent(
            products_with_scores,
            req.query,  # Pass the actual search query
            req.occasions or [],
            req.relationships or [],
            req.personality or [],
            req.age_groups or []
        )
    else:
        enhanced_results = []
        for product, scores in products_with_scores:
            product_copy = product.copy()
            product_copy['match_scores'] = scores
            enhanced_results.append(product_copy)

    elapsed = time.time() - start_time
    print(f"✅ Request completed in {elapsed * 1000:.2f}ms | Products: {len(enhanced_results)} | AI: {req.use_ai}")

    return enhanced_results


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "products_loaded": len(ALL_PRODUCTS),
        "engine": "Accurate Ranking + Concurrent AI Backend v11.0",
        "features": [
            "Accurate occasion-based filtering with scoring",
            "Improved product ranking algorithm",
            "Concurrent AI reasoning generation with GPT-4o-mini",
            "7-word concise gift explanations",
            "Complete product information with pricing",
            "Fast parallel processing"
        ],
        "available_occasions": list(OCCASION_KEYWORDS.keys())
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)