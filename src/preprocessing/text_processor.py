"""Text preprocessing: normalization, tokenization, and conversational indicator extraction."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple
import torch

# Standard special tokens
PAD_TOKEN = "[PAD]"
UNK_TOKEN = "[UNK]"
CLS_TOKEN = "[CLS]"
SEP_TOKEN = "[SEP]"


class TextProcessor:
    """Normalizes conversational text, tokenizes into tensor indices, and extracts digital arrest indicators."""

    SCAM_INDICATOR_PATTERNS = {
        "DIGITAL_ARREST_CLAIM": [
            r"\bdigital arrest\b",
            r"\bvirtually arrested\b",
            r"\bonline arrest\b",
            r"\bdigital custody\b",
            r"\bcourt order via video\b",
        ],
        "LAW_ENFORCEMENT_IMPERSONATION": [
            r"\b(cbi|central bureau of investigation)\b",
            r"\b(ed|enforcement directorate)\b",
            r"\b(crime branch|cyber crime cell)\b",
            r"\b(police inspector|sub-inspector|dcp|acp)\b",
            r"\b(customs department|narcotics control bureau|ncb)\b",
            r"\b(supreme court|high court)\b",
        ],
        "LEGAL_THREAT": [
            r"\barrest warrant\b",
            r"\bnon-bailable warrant\b",
            r"\bfir (registered|lodged)\b",
            r"\bmoney laundering case\b",
            r"\billegal consignment\b",
            r"\bdrug parcel\b",
        ],
        "FINANCIAL_EXTORTION": [
            r"\btransfer (the |all )?money\b",
            r"\bsecurity deposit\b",
            r"\bclearance fee\b",
            r"\brbi verification account\b",
            r"\bgovernment safe account\b",
            r"\bliquidate (mutual funds|fixed deposit)\b",
            r"\bpay (immediately|within \d+ minutes?)\b",
        ],
        "CREDENTIAL_HARVESTING": [
            r"\b(otp|one time password)\b",
            r"\b(upi pin|atm pin)\b",
            r"\b(net banking password|login password)\b",
            r"\b(read out the code|share the code)\b",
        ],
        "COERCION_AND_ISOLATION": [
            r"\bdo not (tell|inform) (anyone|your family|lawyer)\b",
            r"\bstay in a closed room\b",
            r"\bdo not (disconnect|hang up|cut) the call\b",
            r"\bkeep camera on 24 hours\b",
        ],
        "REMOTE_ACCESS_DEMAND": [
            r"\b(anydesk|teamviewer|rustdesk|quicksupport)\b",
            r"\binstall (an |the )?(apk|application)\b",
            r"\bshare your screen\b",
            r"\bgive remote access\b",
        ],
    }

    def __init__(self, vocab_size: int = 5000, max_length: int = 128):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.vocab: Dict[str, int] = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            CLS_TOKEN: 2,
            SEP_TOKEN: 3,
        }
        self.inverse_vocab: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self._compiled_indicators = {
            k: [re.compile(p, re.IGNORECASE) for p in patterns]
            for k, patterns in self.SCAM_INDICATOR_PATTERNS.items()
        }

    @staticmethod
    def normalize_text(text: str) -> str:
        if not text:
            return ""
        text = text.lower().strip()
        text = re.sub(r"\s+", " ", text)
        return text

    def build_vocab_from_texts(self, texts: List[str]) -> None:
        """Constructs frequency-based vocabulary from a list of training texts."""
        word_counts: Dict[str, int] = {}
        for text in texts:
            clean = self.normalize_text(text)
            words = re.findall(r"\b\w+\b", clean)
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1

        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        for w, _ in sorted_words:
            if len(self.vocab) >= self.vocab_size:
                break
            if w not in self.vocab:
                idx = len(self.vocab)
                self.vocab[w] = idx
                self.inverse_vocab[idx] = w

    def tokenize_to_tensor(self, text: str) -> torch.Tensor:
        """Converts raw text to padded/truncated PyTorch token ID tensor (max_length)."""
        clean = self.normalize_text(text)
        words = re.findall(r"\b\w+\b", clean)

        token_ids = [self.vocab[CLS_TOKEN]]
        for w in words:
            if len(token_ids) >= self.max_length - 1:
                break
            token_ids.append(self.vocab.get(w, self.vocab[UNK_TOKEN]))
        token_ids.append(self.vocab[SEP_TOKEN])

        # Pad with PAD_TOKEN
        while len(token_ids) < self.max_length:
            token_ids.append(self.vocab[PAD_TOKEN])

        return torch.tensor(token_ids[:self.max_length], dtype=torch.long)

    def extract_indicators(self, text: str) -> List[str]:
        """Detects relevant conversational indicators in the text."""
        clean = self.normalize_text(text)
        detected = []
        for category, patterns in self._compiled_indicators.items():
            for p in patterns:
                match = p.search(clean)
                if match:
                    detected.append(f"{category}: '{match.group(0)}'")
                    break
        return detected
