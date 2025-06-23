#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np

# Hard‐coded counts per species
counts = {
    "A. thaliana":      {"None": 48, "AI": 0,  "OG": 16, "OG & AI": 0},
    "O. sativa":        {"None": 54, "AI": 0,  "OG": 52, "OG & AI": 0},
    "G. max":           {"None": 68, "AI": 0,  "OG": 69, "OG & AI": 0},
    "S. lycopersicum":  {"None":  3, "AI": 47, "OG":  2, "OG & AI": 52},
}

# Colors – unchanged
category_colors = {
    "OG & AI":        "#be4f53",
    "OG":             "#fff799",
    "AI":             "#f69679",
    "None":           "#DDDDDD",
}

# 1) Desired x-axis order
order = ["S. lycopersicum", "G. max", "O. sativa", "A. thaliana"]

# 2) Extract series in that order
both_vals = [counts[s]["OG & AI"] for s in order]
og_vals   = [counts[s]["OG"]       for s in order]
ai_vals   = [counts[s]["AI"]       for s in order]
none_vals = [counts[s]["None"]     for s in order]

# 3) Compute stacking bottoms: OG & AI bottom → AI → OG → None on top
bottom_both  = np.zeros_like(np.array(both_vals))
bottom_ai    = bottom_both  + np.array(both_vals)
bottom_og    = bottom_ai    + np.array(ai_vals)
bottom_none  = bottom_og    + np.array(og_vals)

# 4) Create the plot
fig, ax = plt.subplots(figsize=(6, 4))
bar_width = 0.5

ax.bar(order, both_vals, width=bar_width, bottom=bottom_both,
       label="OG & AI", color=category_colors["OG & AI"],
       edgecolor="black", linewidth=1)
ax.bar(order, ai_vals,   width=bar_width, bottom=bottom_ai,
       label="AI",       color=category_colors["AI"],
       edgecolor="black", linewidth=1)
ax.bar(order, og_vals,   width=bar_width, bottom=bottom_og,
       label="OG",       color=category_colors["OG"],
       edgecolor="black", linewidth=1)
ax.bar(order, none_vals, width=bar_width, bottom=bottom_none,
       label="None",     color=category_colors["None"],
       edgecolor="black", linewidth=1, hatch="//")

# 5) Styling
# Remove all grid lines
ax.grid(False)
# Remove top and right plot spines (box lines)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_ylabel("Count")
ax.set_title("Predictions by Method for Mode Species BAHDs")

# Legend with black border
leg = ax.legend(frameon=True, loc="upper right")
leg.get_frame().set_edgecolor("black")
leg.get_frame().set_linewidth(1)

# Horizontal x-tick labels
plt.xticks(rotation=0, ha="center")
plt.tight_layout()

# 6) Save as SVG
plt.savefig("stacked_bar_graph.svg", format="svg")
