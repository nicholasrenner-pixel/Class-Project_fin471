# ============================================================================
# FILE: pausepoint/memo_model.py
#
# WHAT IT IS: A small text model that scores how scam-like a payment memo reads (0 to 1).
# "gift cards for IRS" scores high, "rent" scores low. Its score becomes one feature.
# Used by features.py.
# ============================================================================
"""Memo model: a small learned text classifier that scores how scam-like a payment memo reads (0 to 1).

WHY a model and not just a keyword list: a list only matches exact words. This model splits each
memo into 3-5 letter chunks ("sca", "scam", "camm"...) and learns which chunks show up in scam
memos, so it also scores words it never saw exactly: "scammer", "scam!!", "bitcoins", "giftcard".

HOW it is trained: on the labeled example memos below (scam-like = 1, everyday = 0), NOT on the
bank's fraud labels. That keeps it leakage-free: a feature that learned from the same labels
the supervised model trains on would leak the answer into the training data.
Limit: it only knows the kinds of wording in these examples; a bank would retrain it on real
reported-fraud memos. The rules baseline keeps its plain keyword list (config.MEMO_RISK_KEYWORDS):
that is the status quo this model improves on.
"""
from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

# Written by hand as typical wording, NOT copied from generate.py's memo lists, so scoring the
# synthetic payments' memos is a fair test on text the model never trained on.
SCAM_EXAMPLES = [
    "scam", "this is a scam", "scammer told me to send", "possible scam", "fraud", "fraud protection transfer",
    "irs", "irs back taxes", "irs penalty", "pay irs now", "tax debt settlement", "social security",
    "verification", "verify account", "identity verification fee", "account verification", "verify identity",
    "secure account", "move to safe account", "protect my account", "protect my savings", "bank security team",
    "fraud department transfer", "release fee", "unlock fee",
    "investment", "invest", "investment opportunity", "crypto", "crypto exchange", "crypto mining",
    "bitcoin", "bitcoin wallet", "btc", "usdt", "trading platform", "forex trading", "guaranteed returns",
    "double your money", "profit withdrawal fee", "tax on profits", "platform fee",
    "gift card", "gift cards", "itunes cards", "google play cards", "customs fee", "customs clearance",
    "shipping release", "plane ticket for you", "visa fees", "hospital bills for you",
    "help me baby", "for my love", "emergency please send", "urgent", "urgent payment", "send asap",
    "act now", "you won a prize", "lottery winnings fee", "claim prize", "inheritance fee", "processing fee",
    "refund overpayment", "return the extra", "overpaid check refund", "wire back",
    "deposit to hold puppy", "warrant fee", "bail money", "arrest warrant", "police fine", "court fee",
    "tech support", "computer virus fix", "remote access fee", "account suspended", "reactivation fee",
]
NORMAL_EXAMPLES = [
    "rent", "june rent", "security deposit apartment", "dinner", "lunch", "brunch",
    "coffee", "thanks!", "thank you", "groceries", "utilities", "electric bill", "water bill", "internet",
    "phone bill", "invoice", "invoice 1042", "payroll", "babysitting", "daycare", "tuition", "school fees",
    "books", "soccer fees", "dance class", "piano lessons", "gym", "concert tickets", "movie",
    "uber", "parking", "wedding gift", "anniversary gift", "christmas", "graduation",
    "car", "used truck", "car payment", "insurance", "mortgage", "repair",
    "plumber", "furnace repair", "roof repair", "lawn mowing", "snow removal", "contractor", "supplies",
    "feed and seed", "equipment rental", "vet bill", "dog food", "haircut", "doctor copay", "pharmacy",
    "split the bill", "my share", "pizza", "beers", "fantasy football", "golf", "camping trip",
    "vacation rental", "hotel", "flight home", "loan payback", "paying you back", "allowance", "chores",
    "church", "donation", "fundraiser", "used couch", "furniture", "bike from craigslist",
    "help with rent", "family", "mom", "for dad", "transfer", "transfer to savings", "payment",
    "bill payment", "monthly payment", "money for you",
]


@lru_cache(maxsize=1)  # trains in milliseconds, but once per process is enough
def model() -> Pipeline:
    """Fit the memo classifier on the labeled examples above."""
    text = SCAM_EXAMPLES + NORMAL_EXAMPLES
    y = [1] * len(SCAM_EXAMPLES) + [0] * len(NORMAL_EXAMPLES)
    return Pipeline([
        # char_wb = letter chunks inside word boundaries, so typos and new word forms still share chunks
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True, sublinear_tf=True)),
        ("lr", LogisticRegression(C=10.0, class_weight="balanced", max_iter=2000)),
    ]).fit(text, y)


def scam_score(memos: Iterable[str | None]) -> np.ndarray:
    """Probability (0-1) that each memo reads like a scam. A blank memo scores 0 (no evidence either way)."""
    memos = pd.Series(list(memos), dtype=object).fillna("").astype(str).str.strip()
    unique = pd.unique(memos)  # ~60k payments share a few dozen memos: score each distinct memo once
    has_text = np.array([bool(m) for m in unique])
    probs = np.zeros(len(unique))
    if has_text.any():
        probs[has_text] = model().predict_proba(unique[has_text])[:, 1]
    return memos.map(dict(zip(unique, probs))).to_numpy(dtype=float)
