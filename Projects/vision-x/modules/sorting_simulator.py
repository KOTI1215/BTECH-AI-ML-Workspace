from typing import Dict, List, Any

# Default configurable mapping from COCO YOLO labels -> Virtual Sorting Bins
DEFAULT_BIN_RULES: Dict[str, List[str]] = {
    "Recyclables": [
        "bottle", "cup", "wine glass", "bowl", "can", "vase",
    ],
    "Electronics": [
        "cell phone", "laptop", "mouse", "remote", "keyboard", "tv",
        "microwave", "oven", "toaster", "refrigerator", "hair drier",
    ],
    "Food & Organic": [
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
        "hot dog", "pizza", "donut", "cake", "potted plant",
    ],
    "Office & General": [
        "book", "scissors", "clock", "backpack", "umbrella", "handbag",
        "tie", "suitcase", "chair", "dining table", "toothbrush", "fork",
        "knife", "spoon",
    ],
}

BIN_COLORS: Dict[str, str] = {
    "Recyclables": "#06B6D4",       # Cyan
    "Electronics": "#3B82F6",       # Electric Blue
    "Food & Organic": "#10B981",    # Emerald
    "Office & General": "#8B5CF6",  # Purple
    "Unassigned": "#64748B",        # Slate
}


def assign_bin(label: str, bin_rules: Dict[str, List[str]] | None = None) -> str:
    """Assign a detected object label to a sorting bin using configurable rules."""
    rules = bin_rules if bin_rules is not None else DEFAULT_BIN_RULES
    normalized = label.strip().lower()
    for bin_name, keywords in rules.items():
        if normalized in [k.strip().lower() for k in keywords]:
            return bin_name
    return "Unassigned"


def process_detections_for_sorting(
    detections: List[Dict[str, Any]],
    bin_rules: Dict[str, List[str]] | None = None,
) -> Dict[str, Any]:
    """
    Convert real YOLO detections into sorted virtual conveyor items and bin counts.
    This is a software-level simulation clearly separated from AI inference.
    """
    rules = bin_rules if bin_rules is not None else DEFAULT_BIN_RULES
    sorted_items = []
    bin_counts: Dict[str, int] = {name: 0 for name in rules.keys()}
    bin_counts["Unassigned"] = 0

    for item in detections:
        label = item.get("label", "unknown")
        conf = float(item.get("confidence", 0.0))
        target_bin = assign_bin(label, rules)
        bin_counts[target_bin] = bin_counts.get(target_bin, 0) + 1

        sorted_items.append(
            {
                "id": item.get("id", len(sorted_items) + 1),
                "label": label,
                "confidence": conf,
                "target_bin": target_bin,
                "color": BIN_COLORS.get(target_bin, "#64748B"),
            }
        )

    return {
        "items": sorted_items,
        "bin_counts": bin_counts,
        "total_sorted": len(sorted_items),
    }


def render_conveyor_html(items: List[Dict[str, Any]]) -> str:
    """Generate a dark-themed animated HTML/CSS virtual conveyor belt."""
    if not items:
        return """
        <div style="
            background: rgba(15, 23, 42, 0.55);
            border: 1px dashed rgba(148, 163, 184, 0.3);
            border-radius: 14px;
            padding: 36px;
            text-align: center;
            color: #94A3B8;
            font-family: Inter, sans-serif;
        ">
            No objects in conveyor queue yet. Run Object Detection first, then send items here.
        </div>
        """

    cards_html = ""
    for i, item in enumerate(items[:12]):  # display up to 12 animated items on belt
        delay = round(i * 0.25, 2)
        color = item.get("color", "#06B6D4")
        label = item.get("label", "object").title()
        bin_name = item.get("target_bin", "Unassigned")
        conf_pct = round(item.get("confidence", 0) * 100, 1)
        cards_html += f"""
        <div class="vx-item" style="border-color: {color}; animation-delay: {delay}s;">
            <span class="vx-dot" style="background: {color}; box-shadow: 0 0 10px {color};"></span>
            <div class="vx-label">{label} <span class="vx-conf">{conf_pct}%</span></div>
            <div class="vx-arrow">→ <span style="color: {color}; font-weight: 600;">{bin_name}</span></div>
        </div>
        """

    return f"""
    <style>
        .vx-belt-wrap {{
            background: linear-gradient(135deg, rgba(10,15,36,0.92), rgba(5,8,20,0.98));
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 16px;
            padding: 20px;
            font-family: Inter, system-ui, sans-serif;
            overflow: hidden;
        }}
        .vx-belt-track {{
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            padding: 16px;
            border-radius: 10px;
            background: repeating-linear-gradient(
                90deg,
                rgba(30, 41, 59, 0.45) 0px,
                rgba(30, 41, 59, 0.45) 20px,
                rgba(15, 23, 42, 0.65) 20px,
                rgba(15, 23, 42, 0.65) 40px
            );
            background-size: 40px 100%;
            animation: beltMove 1.6s linear infinite;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }}
        @keyframes beltMove {{
            from {{ background-position: 0 0; }}
            to {{ background-position: 40px 0; }}
        }}
        .vx-item {{
            background: rgba(15, 23, 42, 0.88);
            border: 1px solid #06B6D4;
            border-radius: 10px;
            padding: 10px 14px;
            min-width: 170px;
            color: #F8FAFC;
            display: flex;
            flex-direction: column;
            gap: 4px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.35);
            opacity: 0;
            transform: translateX(-18px);
            animation: slideIn 0.55s ease forwards;
        }}
        @keyframes slideIn {{
            to {{
                opacity: 1;
                transform: translateX(0);
            }}
        }}
        .vx-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            margin-bottom: 2px;
        }}
        .vx-label {{
            font-size: 14px;
            font-weight: 600;
        }}
        .vx-conf {{
            font-size: 12px;
            color: #94A3B8;
            font-weight: 400;
            margin-left: 4px;
        }}
        .vx-arrow {{
            font-size: 12px;
            color: #CBD5E1;
        }}
    </style>
    <div class="vx-belt-wrap">
        <div style="font-size:12px; color:#38BDF8; letter-spacing:0.08em; text-transform:uppercase; margin-bottom:10px;">
            Active Virtual Conveyor Line — Real YOLO Outputs Routed
        </div>
        <div class="vx-belt-track">
            {cards_html}
        </div>
    </div>
    """