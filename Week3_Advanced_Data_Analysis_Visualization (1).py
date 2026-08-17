"""
Week 3 Task: Advanced Data Analysis and Visualization in Logistics
Author: Sanjana Gupta

Simulates a hypothetical logistics dataset, performs exploratory data
analysis (central tendencies, distributions, correlations), and
produces visualizations to interpret logistics performance metrics.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------
# Step 1: Data Simulation
# ---------------------------------------------------------------
np.random.seed(42)
n = 100

data = {
    "shipment_id": range(1, n + 1),
    "region": np.random.choice(["North", "South", "East", "West"], size=n),
    "shipping_mode": np.random.choice(["Standard", "Express", "Same Day"], size=n),
    "delivery_time_hours": np.round(np.random.normal(24, 8, n).clip(2, 72), 1),
    "shipment_volume": np.random.randint(10, 500, size=n),
    "transportation_cost": np.round(np.random.normal(1200, 350, n).clip(200, 3000), 2),
}
df = pd.DataFrame(data)

print("Step 1: Dataset simulated.")
print(df.head())

# ---------------------------------------------------------------
# Step 2: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------
print("\nStep 2: Central tendencies (mean, median, std):")
summary = df[["delivery_time_hours", "shipment_volume", "transportation_cost"]].agg(
    ["mean", "median", "std"]
)
print(summary.round(2))

print("\nStep 2: Correlation matrix:")
correlation = df[["delivery_time_hours", "shipment_volume", "transportation_cost"]].corr()
print(correlation.round(2))

# ---------------------------------------------------------------
# Step 3: Visualizations
# ---------------------------------------------------------------

# Visualization 1: Distribution of delivery times (histogram)
# Chosen because it shows the shape/spread of a single continuous variable
plt.figure(figsize=(8, 5))
sns.histplot(df["delivery_time_hours"], bins=15, kde=True, color="#E8622C")
plt.title("Distribution of Delivery Time (Hours)")
plt.xlabel("Delivery Time (Hours)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("viz1_delivery_time_distribution.png", dpi=150)
plt.close()

# Visualization 2: Average transportation cost by region (bar chart)
# Chosen because bar charts compare a metric across discrete categories
plt.figure(figsize=(8, 5))
avg_cost_region = df.groupby("region")["transportation_cost"].mean().sort_values()
sns.barplot(x=avg_cost_region.index, y=avg_cost_region.values, color="#1F2937")
plt.title("Average Transportation Cost by Region")
plt.xlabel("Region")
plt.ylabel("Average Transportation Cost")
plt.tight_layout()
plt.savefig("viz2_avg_cost_by_region.png", dpi=150)
plt.close()

# Visualization 3: Shipment volume vs delivery time (scatter plot)
# Chosen because scatter plots reveal relationships between two continuous variables
plt.figure(figsize=(8, 5))
sns.scatterplot(
    data=df, x="shipment_volume", y="delivery_time_hours",
    hue="shipping_mode", palette="Set2"
)
plt.title("Shipment Volume vs Delivery Time by Shipping Mode")
plt.xlabel("Shipment Volume")
plt.ylabel("Delivery Time (Hours)")
plt.tight_layout()
plt.savefig("viz3_volume_vs_delivery_time.png", dpi=150)
plt.close()

# Visualization 4: Correlation heatmap
# Chosen because heatmaps summarize relationships among multiple variables at once
plt.figure(figsize=(6, 5))
sns.heatmap(correlation, annot=True, cmap="Oranges", fmt=".2f")
plt.title("Correlation Heatmap of Logistics Metrics")
plt.tight_layout()
plt.savefig("viz4_correlation_heatmap.png", dpi=150)
plt.close()

print("\nStep 3: 4 visualizations saved successfully.")

# ---------------------------------------------------------------
# Step 4: Analytical Insights
# ---------------------------------------------------------------
slowest_region = avg_cost_region.idxmax()
fastest_region = avg_cost_region.idxmin()

print("\nStep 4: Key Insights")
print(f"- Region with highest average transportation cost: {slowest_region}")
print(f"- Region with lowest average transportation cost: {fastest_region}")
print(f"- Correlation between shipment volume and delivery time: "
      f"{correlation.loc['shipment_volume', 'delivery_time_hours']:.2f}")
print("- A weak/near-zero correlation suggests delivery time is driven more by "
      "shipping mode and region than by shipment volume alone, pointing to "
      "route and carrier inefficiencies as likely bottlenecks.")
