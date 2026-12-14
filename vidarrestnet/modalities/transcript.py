"""Speech transcription and semantic text analysis modality."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class MatchedIndicator:
    category: str
    pattern: str
    matched_text: str
    severity_weight: float
    is_negated: bool = False
    is_quoted: bool = False
    context_snippet: str = ""


@dataclass
class TranscriptSegment:
    start_time: float
    end_time: float
    text: str
    speaker: Optional[str] = None


class TextNormalizer:
    """Normalizes conversational text for robust pattern matching."""

    @staticmethod
    def normalize(text: str) -> str:
        if not text:
            return ""
        # Remove extra whitespace and standard punctuation except apostrophes and hyphens
        text = text.strip().lower()
        text = re.sub(r"\s+", " ", text)
        return text


class SemanticScamDetector:
    """Explainable semantic pattern detector for digital arrest and coercion tactics.

    Distinguishes:
    - Active scam coercion
    - Benign educational/research discussion
    - Negated statements ("This is not an arrest")
    - Quoted / reported speech ("The article talked about digital arrest scams")
    """

    CATEGORIES = {
        "DIGITAL_ARREST_CLAIM": {
            "weight": 0.95,
            "patterns": [
                r"\bdigital arrest\b",
                r"\bvirtually arrested\b",
                r"\bonline arrest\b",
                r"\bvideo call arrest\b",
                r"\barrested over skype\b",
                r"\barrested over whatsapp\b",
                r"\bdigital custody\b",
                r"\bcourt order via video\b",
            ],
            "description": "Explicit claim of digital arrest or remote online custody",
        },
        "LAW_ENFORCEMENT_IMPERSONATION": {
            "weight": 0.85,
            "patterns": [
                r"\b(cbi|central bureau of investigation)\b",
                r"\b(ed|enforcement directorate)\b",
                r"\b(crime branch|cyber crime cell|cyber cell)\b",
                r"\b(police inspector|sub-inspector|deputy commissioner|dcp|acp)\b",
                r"\b(customs department|narcotics control bureau|ncb)\b",
                r"\b(supreme court|high court|chief justice)\b",
                r"\b(interpol|telecom regulatory authority|trai)\b",
            ],
            "description": "Impersonation of law enforcement, judicial, or regulatory agencies",
        },
        "ARREST_LEGAL_THREAT": {
            "weight": 0.80,
            "patterns": [
                r"\barrest warrant\b",
                r"\bnon-bailable warrant\b",
                r"\bfir (registered|lodged|filed)\b",
                r"\bsend police to your house\b",
                r"\bcancel your passport\b",
                r"\bfreeze your bank accounts?\b",
                r"\bgo to jail\b",
                r"\bimmediate arrest\b",
                r"\bmoney laundering case\b",
                r"\billegal consignment\b",
                r"\bdrug parcel\b",
            ],
            "description": "Threats of immediate arrest, imprisonment, or account freezing",
        },
        "FINANCIAL_PAYMENT_DEMAND": {
            "weight": 0.90,
            "patterns": [
                r"\btransfer (the |all )?money\b",
                r"\bsecurity deposit\b",
                r"\bclearance fee\b",
                r"\brbi verification account\b",
                r"\bgovernment safe account\b",
                r"\bmutual funds? (liquidate|break|redeem)\b",
                r"\bfixed deposit (liquidate|break|close)\b",
                r"\bpay (immediately|right now|within \d+ minutes?)\b",
                r"\breimbursement will be sent\b",
            ],
            "description": "Demands for urgent monetary transfer, liquidation of assets, or security deposits",
        },
        "CREDENTIAL_THEFT": {
            "weight": 0.95,
            "patterns": [
                r"\b(otp|one time password)\b",
                r"\b(upi pin|atm pin|secret pin)\b",
                r"\b(net banking password|login password)\b",
                r"\b(card verification value|cvv)\b",
                r"\b(read out the code|share the code)\b",
                r"\b(16 digit card number|account credentials)\b",
            ],
            "description": "Solicitation of OTPs, UPI PINs, passwords, or banking security credentials",
        },
        "COERCION_ISOLATION_URGENCY": {
            "weight": 0.75,
            "patterns": [
                r"\bdo not (tell|inform) (anyone|your family|friends|parents|spouse)\b",
                r"\bkeep this (strictly )?confidential\b",
                r"\bdo not (disconnect|hang up|cut) the call\b",
                r"\bstay in a closed room\b",
                r"\bdo not talk to any lawyer\b",
                r"\bnational security secret\b",
                r"\bkeep camera on 24 hours\b",
            ],
            "description": "Isolation tactics, secrecy mandates, and extreme psychological coercion",
        },
        "REMOTE_ACCESS_REQUEST": {
            "weight": 0.85,
            "patterns": [
                r"\b(anydesk|any desk)\b",
                r"\b(teamviewer|team viewer)\b",
                r"\b(rustdesk|rust desk)\b",
                r"\b(quicksupport|quick support)\b",
                r"\binstall (an |the )?(apk|application|monitoring tool)\b",
                r"\bshare your screen\b",
                r"\bgive remote access\b",
            ],
            "description": "Requests to install remote access tools or share desktop/mobile screens",
        },
    }

    # Negation words that cancel out threats if directly preceding them
    NEGATION_TERMS = {
        "not",
        "never",
        "no",
        "fake",
        "scam",
        "fraud",
        "beware",
        "don't",
        "dont",
        "cannot",
        "warning",
        "caution",
        "prevent",
        "report",
        "studying",
        "researching",
        "investigating",
    }

    # Benign context indicators: if these appear in the conversation, they provide protective context
    BENIGN_CONTEXT_PATTERNS = [
        r"\b(awareness|advisory|psa|alert) (about|regarding)\b",
        r"\b(how to protect|how to identify|tips to avoid)\b",
        r"\b(scam alert|fraud warning|cybercrime awareness)\b",
        r"\b(educational (seminar|webinar|workshop|presentation))\b",
        r"\b(studying|researching|analyzing) (scams?|threats?)\b",
    ]

    def __init__(self, embedding_dim: int = 64):
        self.embedding_dim = embedding_dim
        self._compiled_categories = {}
        for cat, info in self.CATEGORIES.items():
            compiled = [re.compile(p, re.IGNORECASE) for p in info["patterns"]]
            self._compiled_categories[cat] = (compiled, info["weight"], info["description"])
        self._compiled_benign = [re.compile(p, re.IGNORECASE) for p in self.BENIGN_CONTEXT_PATTERNS]

    def has_benign_framing(self, full_text: str) -> bool:
        """Checks if the discourse as a whole is an educational, awareness, or research discussion."""
        for pattern in self._compiled_benign:
            if pattern.search(full_text):
                return True
        return False

    def is_negated_or_quoted(self, text: str, match_start: int, match_end: int) -> Tuple[bool, bool]:
        """Detects whether a matched keyword is negated or in quotation marks."""
        # Check quotation marks surrounding the match
        prefix = text[max(0, match_start - 30):match_start]
        suffix = text[match_end:min(len(text), match_end + 30)]

        is_quoted = (
            ('"' in prefix and '"' in suffix) or
            ("'" in prefix and "'" in suffix) or
            ('“' in prefix and '”' in suffix)
        )

        # Check negation within a 5-word window before the match
        words_before = re.findall(r"\b\w+\b", prefix.lower())[-5:]
        is_negated = any(w in self.NEGATION_TERMS for w in words_before)

        return is_negated, is_quoted

    def analyze(self, text: str) -> Tuple[List[MatchedIndicator], float, bool]:
        """Analyzes transcript text and returns matched indicators, heuristic score (0.0 - 1.0), and benign flag."""
        normalized = TextNormalizer.normalize(text)
        if not normalized:
            return [], 0.0, False

        benign_framing = self.has_benign_framing(normalized)
        matched_indicators: List[MatchedIndicator] = []
        category_hits: Dict[str, float] = {}

        for cat, (patterns, weight, desc) in self._compiled_categories.items():
            for p in patterns:
                for match in p.finditer(normalized):
                    start, end = match.start(), match.end()
                    is_negated, is_quoted = self.is_negated_or_quoted(normalized, start, end)

                    snippet_start = max(0, start - 25)
                    snippet_end = min(len(normalized), end + 25)
                    snippet = normalized[snippet_start:snippet_end]

                    ind = MatchedIndicator(
                        category=cat,
                        pattern=p.pattern,
                        matched_text=match.group(0),
                        severity_weight=weight,
                        is_negated=is_negated,
                        is_quoted=is_quoted,
                        context_snippet=snippet,
                    )
                    matched_indicators.append(ind)

                    # Only accumulate active, non-negated, non-quoted hits into the risk score
                    if not is_negated and not is_quoted:
                        category_hits[cat] = max(category_hits.get(cat, 0.0), weight)

        # Compute combined score
        if not category_hits:
            base_score = 0.0
        else:
            # Weighted multi-indicator scoring with diminishing returns
            values = sorted(category_hits.values(), reverse=True)
            accumulated = values[0]
            for v in values[1:]:
                accumulated += (1.0 - accumulated) * (v * 0.45)
            base_score = min(1.0, accumulated)

        # Apply benign framing mitigation: if it's explicitly educational/research, discount score
        if benign_framing:
            # Significant mitigation but keep track
            final_score = base_score * 0.25
        else:
            final_score = base_score

        return matched_indicators, float(final_score), benign_framing

    def extract_semantic_embedding(self, text: str) -> np.ndarray:
        """Extracts a fixed-dimensional (64-dim) continuous semantic feature vector."""
        vec = np.zeros(self.embedding_dim, dtype=np.float32)
        if not text:
            return vec

        indicators, score, is_benign = self.analyze(text)

        # Slots 0-6: category active indicator flags
        cat_keys = list(self.CATEGORIES.keys())
        for i, k in enumerate(cat_keys):
            if any(ind.category == k and not ind.is_negated for ind in indicators):
                vec[i] = 1.0

        # Slot 7: total indicator count
        vec[7] = min(10.0, float(len(indicators))) / 10.0
        # Slot 8: overall heuristic score
        vec[8] = score
        # Slot 9: benign flag
        vec[9] = 1.0 if is_benign else 0.0

        # Remaining slots: simple character n-gram hash projection for vocabulary continuity
        words = text.lower().split()
        for idx, w in enumerate(words):
            h = hash(w) % (self.embedding_dim - 10) + 10
            vec[h] = np.tanh(vec[h] + 0.1)

        # Normalize L2
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec
