#!/usr/bin/env python3
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as mpl
# Scientific figure styling
mpl.rcParams.update({
    'figure.figsize': (6, 4),
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'sans-serif'],
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.spines.left': True,
    'axes.spines.bottom': True,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.linewidth': 0.5,
    'grid.alpha': 0.7,
    'axes.axisbelow': True
})

# Hard-coded counts per species
counts = {
    "A. thaliana":          {"None": 48, "Donor Type": 0,  "OG": 16, "OG & Donor Type": 0},
    "O. sativa":            {"None": 54, "Donor Type": 0,  "OG": 52, "OG & Donor Type": 0},
    "G. max":               {"None": 68, "Donor Type": 0,  "OG": 69, "OG & Donor Type": 0},
    "S lycopersicum":       {"None":  3, "Donor Type": 47, "OG":  2, "OG & Donor Type": 52},
}

# choose a distinct, muted palette
category_colors = {
    "None":           "#CCCCCC",
    "Donor Type":     "#D95F02",
    "OG":             "#1B9E77",
    "OG & Donor Type":"#7570B3"
}

# 1) Define the order of species on the x-axis
order = ["S lycopersicum", "G. max", "O. sativa", "A. thaliana"]

# 2) Extract data arrays in that order
none_vals   = [counts[s]["None"]               for s in order]
donor_vals  = [counts[s]["Donor Type"]         for s in order]
og_vals     = [counts[s]["OG"]                 for s in order]
both_vals   = [counts[s]["OG & Donor Type"]    for s in order]

# 3) Compute the stack bottoms
bottom1 = np.array(none_vals)
bottom2 = bottom1 + np.array(donor_vals)
bottom3 = bottom2 + np.array(og_vals)

# 4) Create the plot
fig, ax = plt.subplots()

ax.bar(order, none_vals,    label="None",           color=category_colors["None"],           edgecolor='white', linewidth=0.5)
ax.bar(order, donor_vals,   bottom=bottom1, label="Donor Type", color=category_colors["Donor Type"],   edgecolor='white', linewidth=0.5)
ax.bar(order, og_vals,      bottom=bottom2, label="OG",         color=category_colors["OG"],            edgecolor='white', linewidth=0.5)
ax.bar(order, both_vals,    bottom=bottom3, label="OG & Donor Type", color=category_colors["OG & Donor Type"], edgecolor='white', linewidth=0.5)

# 5) Labels, title, legend, formatting
legend = ax.legend(frameon=False, loc='upper right')
ax.set_ylabel("Count", labelpad=6)
ax.set_title("Predictions by Method for Model Species BAHDs", pad=10)
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("stacked_bar_graph.svg", format="svg", dpi=300)
