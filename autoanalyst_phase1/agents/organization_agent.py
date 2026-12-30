"""
agents/organization_agent.py — Agent 5: Insight Organization Agent

Implements the core Insight Organization architecture from the InsightLens base paper
(IEEE TVCG 2025, Weng et al.).

Role:
Takes discrete extracted insights and dataset attributes, and organizes them into:
1. Topic Hierarchy (Topic Tree): Groups insights into semantic topic clusters and subtopics.
2. Attribute Minimap (Coverage Matrix): Maps dataset attributes to insights, identifying
   which attributes have been thoroughly explored vs which ones remain unexplored blindspots.
3. Coordinated Filtering Metadata: Allows the user to navigate insights by topic or attribute.
"""

import re
from typing import List, Dict, Any


def organize_insights(insights: List[Dict[str, Any]], columns: List[str]) -> Dict[str, Any]:
    """
    Organizes insights into a hierarchical topic structure and an attribute-to-insight
    coverage minimap matching the InsightLens base paper specification.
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
            col_l = str(col).lower()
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
            elif len(norm_col) >= 4 and norm_col in text:
                matched = True
            elif len(col_l) >= 4 and col_l in text:
                matched = True
            elif len(sig_tokens) >= 2:
                # Match if >= 2 meaningful tokens from snake_case / camelCase appear (e.g. "distance" + "city", "age" + "year")
                token_hits = sum(1 for t in sig_tokens if t in text)
                if token_hits >= 2:
                    matched = True
            elif len(sig_tokens) == 1 and len(sig_tokens[0]) >= 4 and sig_tokens[0] in text:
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

    # ─── 2. Topic Hierarchy: Cluster insights by semantic topic tree ───
    topics_map = {}
    for idx, item in enumerate(insights):
        raw_topic = item.get("topic") if isinstance(item, dict) else "General Finding"
        if not raw_topic or raw_topic.strip() == "":
            raw_topic = "Strategic Finding"

        # Determine parent category
        t_lower = raw_topic.lower()
        if any(k in t_lower for k in ["temporal", "month", "year", "time", "trend", "season", "growth"]):
            parent = "Temporal & Trend Dynamics"
        elif any(k in t_lower for k in ["competiti", "market", "brand", "position", "rival", "segment", "disparit"]):
            parent = "Segment & Market Structure"
        elif any(k in t_lower for k in ["price", "pricing", "cost", "revenue", "sales", "tier", "profit"]):
            parent = "Revenue & Pricing Architecture"
        elif any(k in t_lower for k in ["driver", "correlat", "predict", "model", "accuracy", "algorithm", "feature"]):
            parent = "Key Drivers & Predictive Modeling"
        elif any(k in t_lower for k in ["skew", "asymmetry", "distribution", "tail", "outlier", "cluster"]):
            parent = "Distribution & Statistical Structure"
        elif any(k in t_lower for k in ["hygiene", "integrity", "risk", "missing", "quality", "clean"]):
            parent = "Data Hygiene & Integrity"
        else:
            parent = "Domain Findings"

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

