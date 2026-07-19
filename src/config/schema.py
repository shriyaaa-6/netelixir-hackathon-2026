"""
Platform schema definitions.

This module defines how each advertising platform maps its native
column names into the project's standardized schema.

No platform-specific logic should exist outside this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


# ==============================================================================
# Platform Schema Definition
# ==============================================================================

@dataclass(frozen=True)
class PlatformSchema:
    """
    Schema definition for an advertising platform.
    """

    name: str

    column_mapping: Dict[str, str]

    unit_conversions: Dict[str, float]

    required_columns: tuple[str, ...]

    optional_columns: tuple[str, ...]


# ==============================================================================
# Google Ads
# ==============================================================================

GOOGLE_SCHEMA = PlatformSchema(

    name="google",

    column_mapping={

        "segments_date": "date",

        "campaign_name": "campaign_name",

        "campaign_advertising_channel_type": "campaign_type",

        "metrics_cost_micros": "spend",

        "campaign_budget_amount": "budget",

        "metrics_conversions_value": "revenue",

        "metrics_clicks": "clicks",

        "metrics_impressions": "impressions",

        "metrics_conversions": "conversions",
    },

    # Divide spend by 1,000,000
    unit_conversions={
        "spend": 1_000_000,
    },

    required_columns=(
        "segments_date",
        "campaign_name",
        "metrics_cost_micros",
    ),

    optional_columns=(
        "campaign_budget_amount",
        "metrics_conversions",
        "metrics_conversions_value",
    ),
)

# ==============================================================================
# Meta Ads
# ==============================================================================

META_SCHEMA = PlatformSchema(

    name="meta",

    column_mapping={

        "date_start": "date",

        "campaign_name": "campaign_name",

        "daily_budget": "budget",

        "spend": "spend",

        "conversion": "revenue",

        "clicks": "clicks",

        "impressions": "impressions",

        "ctr": "ctr",

        "cpc": "cpc",

        "cpm": "cpm",
    },

    unit_conversions={},

    required_columns=(
        "date_start",
        "campaign_name",
        "spend",
    ),

    optional_columns=(
        "daily_budget",
        "conversion",
        "ctr",
        "cpc",
        "cpm",
    ),
)

# ==============================================================================
# Microsoft / Bing Ads
# ==============================================================================

BING_SCHEMA = PlatformSchema(

    name="bing",

    column_mapping={

        "TimePeriod": "date",

        "CampaignName": "campaign_name",

        "CampaignType": "campaign_type",

        "Spend": "spend",

        "DailyBudget": "budget",

        "Revenue": "revenue",

        "Clicks": "clicks",

        "Impressions": "impressions",

        "Conversions": "conversions",
    },

    unit_conversions={},

    required_columns=(
        "TimePeriod",
        "CampaignName",
        "Spend",
    ),

    optional_columns=(
        "Revenue",
        "DailyBudget",
        "Conversions",
    ),
)

# ==============================================================================
# Registry
# ==============================================================================

PLATFORM_SCHEMAS: Dict[str, PlatformSchema] = {

    "google": GOOGLE_SCHEMA,

    "meta": META_SCHEMA,

    "bing": BING_SCHEMA,
}


# ==============================================================================
# Helper
# ==============================================================================

def get_schema(platform: str) -> PlatformSchema:
    """
    Return the schema for a platform.

    Parameters
    ----------
    platform : str

    Returns
    -------
    PlatformSchema
    """

    try:
        return PLATFORM_SCHEMAS[platform.lower()]

    except KeyError as exc:

        raise ValueError(
            f"Unsupported platform '{platform}'."
        ) from exc