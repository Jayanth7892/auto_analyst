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
        if isinstance(item, dict):
            text = f"{item.get('topic', '')} {item.get('headline', '')} {item.get('narrative', '')} {item.get('takeaway', '')}".lower()
        else:
            text = str(item).lower()

        item_attributes = []
        for col, pattern in col_patterns.items():
            col_l = str(col).lower()
            # Direct match or partial keyword match for multi-word columns (e.g. "Price", "RAM", "Battery")
            matched = False
            if pattern.search(text):
                matched = True
            elif len(col_l) >= 4 and col_l in text:
                matched = True
            elif any(token in text for token in col_l.split() if len(token) >= 4 and token not in ["name", "data", "type", "date"]):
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
        if any(k in t_lower for k in ["competiti", "market", "brand", "position", "rival"]):
            parent = "Competitive Dynamics"
        elif any(k in t_lower for k in ["price", "pricing", "cost", "revenue", "tier"]):
            parent = "Pricing & Economic Architecture"
        elif any(k in t_lower for k in ["hardware", "spec", "standard", "baseline", "feature", "bundle"]):
            parent = "Product & Specification Standards"
        elif any(k in t_lower for k in ["skew", "asymmetry", "distribution", "tail", "outlier"]):
            parent = "Distribution & Volume Structure"
        elif any(k in t_lower for k in ["hygiene", "integrity", "risk", "missing", "quality"]):
            parent = "Data Hygiene & Measurement Risks"
        elif any(k in t_lower for k in ["model", "predict", "accuracy", "algorithm"]):
            parent = "Predictive & Machine Learning Modeling"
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

