"""
agents/organization_agent.py — Agent 5: Insight Organization Agent

Implements the core Insight Organization architecture from the InsightLens base paper
(IEEE TVCG 2025, Weng et al.).

Role (the LLM groups insights by meaning; plain code verifies, links and counts):
Takes discrete extracted insights and dataset attributes, and organizes them into:
1. Topic Hierarchy (Topic Tree): Groups insights into semantic topic clusters and subtopics.
2. Attribute Minimap (Coverage Matrix): Maps dataset attributes to insights, identifying
   which attributes have been thoroughly explored vs which ones remain unexplored blindspots.
3. Coordinated Filtering Metadata: Allows the user to navigate insights by topic or attribute.
"""

import json
import os
import re
import sys
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.column_utils import has_id_name
from core.llm_client import call_llm

SYSTEM_PROMPT = """You organize data insights into topics so a reader can browse them.
You will be given numbered insights about one dataset.

Rules:
- Group insights that are about the same subject. Judge by meaning, not by shared words.
- Use 2 to 5 topics. A topic may hold a single insight if it is about something different.
- Put every insight number in exactly one topic.
- Name each topic in 2 to 5 plain words specific to this dataset, such as "Survival by Gender"
  or "Monthly Revenue". Avoid vague names such as "Key Findings", "General" or "Other".
- Do not put figures in topic names, and do not rewrite the insights.

Respond with ONLY a JSON object in exactly this shape:
{"topics": [{"name": "<topic name>", "insights": [1, 3]}]}
"""


def _group_with_llm(insights: List[Dict[str, Any]]) -> Dict[int, str]:
    """
    Ask the LLM which topic each insight belongs to. Returns {insight index: topic name}.
    Unknown numbers, repeats and unusable names are discarded here; any insight left
    without a topic is placed by the keyword rules. Returns {} if the call fails.
    """
    listing = "\n".join(
        f"{i + 1}. {item.get('headline', '')} - {str(item.get('narrative', ''))[:300]}"
        for i, item in enumerate(insights))
    try:
        topics = json.loads(call_llm(SYSTEM_PROMPT, listing, temperature=0.0, expect_json=True))["topics"]
        assigned = {}
        for topic in topics:
            name = " ".join(str(topic.get("name") or "").split())
            if not name or len(name) > 60:
                continue
            for number in topic.get("insights") or []:
                if isinstance(number, int) and not isinstance(number, bool) and 1 <= number <= len(insights):
                    assigned.setdefault(number - 1, name)
        return assigned
    except Exception as e:
        print(f"[Organization Agent] LLM grouping failed ({str(e)[:150]}) - using keyword rules.")
        return {}


def _closest_topic(item: Dict[str, Any], insights: List[Dict[str, Any]]) -> str | None:
    """Existing LLM topic whose insights share the most columns with this one (at least half)."""
    mine = set(item.get("attributes_involved") or [])
    best_name, best_score = None, 0.0
    for other in insights:
        theirs = set(other.get("attributes_involved") or []) if isinstance(other, dict) else set()
        if other is item or not mine or not theirs or not other.get("topic_group"):
            continue
        score = len(mine & theirs) / len(mine | theirs)
        if score > best_score:
            best_name, best_score = other["topic_group"], score
    return best_name if best_score >= 0.5 else None


def organize_insights(insights: List[Dict[str, Any]], columns: List[str], use_llm: bool = False) -> Dict[str, Any]:
    """
    Organizes insights into a topic hierarchy and an attribute coverage minimap, as in InsightLens.

    The LLM only decides which insights belong together (use_llm=True, once per analysis).
    Plain code checks that grouping, links insights to columns and computes all counts.
    Chat calls this without the LLM: a new insight joins the closest existing topic.
    """
    if not insights:
        return {
            "topic_tree": [],
            "attribute_minimap": {col: {"count": 0, "insight_indices": [], "status": "unexplored"} for col in columns},
            "coverage_stats": {"total_attributes": len(columns), "explored_attributes": 0, "coverage_pct": 0.0}
        }

    # ─── 1. Attribute Minimap: Map each column to the insights that reference it ───
    attribute_minimap = {}
    col_patterns = {col: re.compile(r'\b' + re.escape(str(col).lower()) + r'\b', re.IGNORECASE) for col in columns}

    for col in columns:
        attribute_minimap[col] = {
            "name": col,
            "count": 0,
            "insight_indices": [],
            "status": "unexplored"
        }

    for idx, item in enumerate(insights):
        # Text to scan for attribute mentions
        text = ""
        existing_attrs = set()
        if isinstance(item, dict):
            text = f"{item.get('topic', '')} {item.get('headline', '')} {item.get('narrative', '')} {item.get('takeaway', '')}".lower()
            existing_attrs = {str(a) for a in (item.get("attributes_involved") or []) if a in attribute_minimap}
        else:
            text = str(item).lower()

        item_attributes = []
        for col, pattern in col_patterns.items():
            # Normalize underscores, hyphens, and camelCase (e.g. distance_to_city_km -> "distance to city km")
            norm_col = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(col))
            norm_col = re.sub(r'[_\-./]+', ' ', norm_col).lower().strip()
            stop_tokens = {"name", "data", "type", "date", "time", "the", "and", "for", "with", "from", "num", "col", "pct"}
            sig_tokens = [t for t in norm_col.split() if len(t) >= 3 and t not in stop_tokens]

            matched = False
            if col in existing_attrs:
                matched = True
            elif pattern.search(text):
                matched = True
            elif re.search(r'\b' + re.escape(norm_col) + r'\b', text):
                matched = True
            elif has_id_name(col):
                pass        # 'passengers' is not a mention of PassengerId; an ID needs its full name
            elif len(sig_tokens) >= 2:
                # Match if >= 2 meaningful tokens from snake_case / camelCase appear (e.g. "distance" + "city", "age" + "year")
                token_hits = sum(1 for t in sig_tokens if re.search(r'\b' + re.escape(t) + r'(?:s|es)?\b', text))
                if token_hits >= 2:
                    matched = True
            elif len(sig_tokens) == 1 and len(sig_tokens[0]) >= 4 and re.search(r'\b' + re.escape(sig_tokens[0]) + r'(?:s|es)?\b', text):
                matched = True

            if matched:
                item_attributes.append(col)
                attribute_minimap[col]["count"] += 1
                attribute_minimap[col]["insight_indices"].append(idx)
                attribute_minimap[col]["status"] = "explored"

        if isinstance(item, dict):
            item["attributes_involved"] = item_attributes

    explored_count = sum(1 for v in attribute_minimap.values() if v["status"] == "explored")
    coverage_pct = round((explored_count / max(len(columns), 1)) * 100, 1)

    # ─── 2. Topic Hierarchy: LLM grouping where available, keyword rules otherwise ───
    if use_llm and all(isinstance(item, dict) for item in insights):
        for idx, name in _group_with_llm(insights).items():
            insights[idx]["topic_group"] = name

    topics_map = {}
    for idx, item in enumerate(insights):
        raw_topic = item.get("topic") if isinstance(item, dict) else "General Finding"
        if not raw_topic or raw_topic.strip() == "":
            raw_topic = "Strategic Finding"

        # Determine parent category
        t_lower = raw_topic.lower()
        if any(k in t_lower for k in ["temporal", "month", "year", "time", "trend", "season", "growth"]):
            parent = "Changes over time"
        elif any(k in t_lower for k in ["competiti", "market", "brand", "position", "rival", "segment", "disparit"]):
            parent = "Groups compared"
        elif any(k in t_lower for k in ["price", "pricing", "cost", "revenue", "sales", "tier", "profit"]):
            parent = "Prices and sales"
        elif any(k in t_lower for k in ["driver", "correlat", "predict", "model", "accuracy", "algorithm", "feature"]):
            parent = "Links and predictions"
        elif any(k in t_lower for k in ["skew", "asymmetry", "distribution", "tail", "outlier", "cluster"]):
            parent = "Spread of values"
        elif any(k in t_lower for k in ["hygiene", "integrity", "risk", "missing", "quality", "clean"]):
            parent = "Data quality"
        else:
            parent = "Other findings"

        if isinstance(item, dict):
            if not item.get("topic_group"):
                label = " ".join(str(item.get("topic_label") or "").split())[:40]
                label = " ".join(w[:1].upper() + w[1:] for w in label.split())
                item["topic_group"] = _closest_topic(item, insights) or label
            parent = item["topic_group"] or parent

        if parent not in topics_map:
            topics_map[parent] = {}

        if raw_topic not in topics_map[parent]:
            topics_map[parent][raw_topic] = []

        topics_map[parent][raw_topic].append(idx)

    # Format into hierarchical tree
    topic_tree = []
    for parent_name, subtopics in topics_map.items():
        sub_list = []
        parent_indices = set()
        for sub_name, indices in subtopics.items():
            sub_list.append({
                "name": sub_name,
                "count": len(indices),
                "insight_indices": indices
            })
            parent_indices.update(indices)

        topic_tree.append({
            "name": parent_name,
            "total_count": len(parent_indices),
            "insight_indices": sorted(list(parent_indices)),
            "subtopics": sub_list
        })

    return {
        "topic_tree": topic_tree,
        "attribute_minimap": attribute_minimap,
        "coverage_stats": {
            "total_attributes": len(columns),
            "explored_attributes": explored_count,
            "unexplored_attributes": len(columns) - explored_count,
            "coverage_pct": coverage_pct
        }
    }

