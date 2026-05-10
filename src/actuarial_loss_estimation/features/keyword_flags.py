"""Binary keyword flags + severity score derived from ClaimDescription."""
from __future__ import annotations

import pandas as pd

MECHANISMS: dict[str, str] = {
    "claim_desc_has_fall":       r"\b(fall|fell|slip|slipped|trip|tripped)\b",
    "claim_desc_has_strain":     r"\b(strain|strained|sprain|sprained|overexert)\b",
    "claim_desc_has_laceration": r"\b(laceration|lacerated|cut|cuts|puncture)\b",
    "claim_desc_has_fracture":   r"\b(fracture|fractures|fractured|broken|break|crack)\b",
    "claim_desc_has_crush":      r"\b(crush|crushed|pinch|caught)\b",
    "claim_desc_has_burn":       r"\b(burn|burns|burned|scald|scalded)\b",
}
BODY_PARTS: dict[str, str] = {
    "claim_desc_has_shoulder":   r"\b(shoulder|rotator)\b",
    "claim_desc_has_wrist_hand": r"\b(wrist|hand|finger|thumb|palm)\b",
    "claim_desc_has_leg_knee":   r"\b(leg|knee|ankle|foot|feet|toe)\b",
    "claim_desc_has_back_neck":  r"\b(back|lumbar|spine|spinal|neck|cervical)\b",
    "claim_desc_has_head":       r"\b(head|skull|concussion|brain)\b",
    "claim_desc_has_eye":        r"\b(eye|eyes|vision|ocular)\b",
}
SEVERITY: dict[str, str] = {
    "claim_desc_has_surgery":    r"\b(surgery|surgical|operation|operated|procedure)\b",
    "claim_desc_has_amputation": r"\b(amput|amputat)\b",
    "claim_desc_has_permanent":  r"\b(permanent|chronic|disability|disabled)\b",
    "claim_desc_has_bilateral":  r"\b(bilateral|both)\b",
}

ALL_PATTERNS: dict[str, str] = {**MECHANISMS, **BODY_PARTS, **SEVERITY}

HIGH_SEVERITY_KEYS: list[str] = [
    "claim_desc_has_fracture", "claim_desc_has_crush", "claim_desc_has_burn",
    "claim_desc_has_surgery",  "claim_desc_has_amputation", "claim_desc_has_permanent",
    "claim_desc_has_back_neck", "claim_desc_has_head",
]


def add_keyword_flags(df: pd.DataFrame, text_col: str = "ClaimDescription") -> pd.DataFrame:
    """Extract binary injury-mechanism, body-part, and severity keyword flags."""
    desc = df[text_col].fillna("").astype(str).str.lower()

    feats: dict = {
        col: desc.str.contains(pat, regex=True).astype(int)
        for col, pat in ALL_PATTERNS.items()
    }
    feats["claim_desc_severity_score"] = sum(
        feats[k] for k in HIGH_SEVERITY_KEYS if k in feats
    )
    return pd.DataFrame(feats, index=df.index)
