import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/flights_cleaned.csv")

# Create folder for graphs
Path("graphs").mkdir(exist_ok=True)

print("=" * 50)
print("FLIGHT DELAY STATISTICAL ANALYSIS")
print("=" * 50)

# 1. Descriptive statistics
delay = df["Delay_Minutes"]

print("\nDESCRIPTIVE STATISTICS")
print("Total flights:", len(df))
print("Mean:", round(delay.mean(), 2))
print("Median:", delay.median())
print("Mode:", delay.mode().tolist())
print("Variance:", round(delay.var(), 2))
print("Standard Deviation:", round(delay.std(), 2))
print("Minimum:", delay.min())
print("Maximum:", delay.max())
print("Range:", delay.max() - delay.min())

# 2. Frequency distribution
frequency = df["Delay_Status"].value_counts().reindex(
    [0, 1], fill_value=0
)

frequency.index = ["On Time", "Delayed"]

print("\nFREQUENCY DISTRIBUTION")
print(frequency)

print("\nRELATIVE FREQUENCY (%)")
print((frequency / len(df) * 100).round(2))

# 3. Delay probability by airline
airline_stats = df.groupby("Airline")[
    "Delay_Status"
].agg(["count", "sum", "mean"])

airline_stats.columns = [
    "Total Flights", "Delayed Flights", "Delay Probability"
]

airline_stats["Delay Percentage"] = (
    airline_stats["Delay Probability"] * 100
)

print("\nDELAY PROBABILITY BY AIRLINE")
print(airline_stats.round(3))

# 4. Delay probability by weather
weather_stats = df.groupby("Weather")[
    "Delay_Status"
].agg(["count", "sum", "mean"])

weather_stats.columns = [
    "Total Flights", "Delayed Flights", "Delay Probability"
]

weather_stats["Delay Percentage"] = (
    weather_stats["Delay Probability"] * 100
)

print("\nDELAY PROBABILITY BY WEATHER")
print(weather_stats.round(3))

# 5. Delay probability by departure time
time_stats = df.groupby("Time_Category")[
    "Delay_Status"
].agg(["count", "sum", "mean"])

time_stats.columns = [
    "Total Flights", "Delayed Flights", "Delay Probability"
]

time_stats["Delay Percentage"] = (
    time_stats["Delay Probability"] * 100
)

print("\nDELAY PROBABILITY BY TIME")
print(time_stats.round(3))

# 6. Random sampling
sample = df.sample(
    n=min(1000, len(df)),
    random_state=42
)

print("\nRANDOM SAMPLING")
print("Population size:", len(df))
print("Sample size:", len(sample))
print("Population mean:", round(delay.mean(), 2))
print("Sample mean:",
      round(sample["Delay_Minutes"].mean(), 2))

sample.to_csv("data/sample_1000.csv", index=False)

# 7. Graph: delayed vs on-time flights
plt.figure(figsize=(7, 7))

plt.pie(
    frequency,
    labels=frequency.index,
    autopct="%1.1f%%",
    colors=["#2A9D8F", "#E76F51"],
    startangle=90
)

plt.title("Delayed vs On-Time Flights")
plt.tight_layout()
plt.savefig("graphs/flight_status.png", dpi=200)
plt.close()

# 8. Graph: delay duration histogram
plt.figure(figsize=(10, 6))

plt.hist(
    delay,
    bins=80,
    color="#457B9D",
    edgecolor="white"
)

plt.title("Frequency Distribution of Departure Delays")
plt.xlabel("Departure Delay (Minutes)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("graphs/delay_histogram.png", dpi=200)
plt.close()

# 9. Graph: airline comparison
plt.figure(figsize=(12, 7))

airline_stats["Delay Percentage"].sort_values().plot(
    kind="barh",
    color="#457B9D"
)

plt.title("Flight Delay Percentage by Airline")
plt.xlabel("Delay Percentage (%)")
plt.ylabel("Airline")
plt.tight_layout()
plt.savefig("graphs/airline_comparison.png", dpi=200)
plt.close()

# 10. Graph: weather comparison
plt.figure(figsize=(9, 6))

weather_stats["Delay Percentage"].plot(
    kind="bar",
    color="#2A9D8F"
)

plt.title("Flight Delay Percentage by Weather")
plt.xlabel("Weather Condition")
plt.ylabel("Delay Percentage (%)")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("graphs/weather_comparison.png", dpi=200)
plt.close()

# 11. Graph: departure time comparison
plt.figure(figsize=(9, 6))

time_stats["Delay Percentage"].reindex(
    ["Morning", "Afternoon", "Evening", "Night"]
).plot(
    kind="bar",
    color="#E9C46A"
)

plt.title("Flight Delay Percentage by Departure Time")
plt.xlabel("Departure Time")
plt.ylabel("Delay Percentage (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/time_comparison.png", dpi=200)
plt.close()

# 12. Save statistical results
airline_stats.to_csv("data/airline_statistics.csv")
weather_stats.to_csv("data/weather_statistics.csv")
time_stats.to_csv("data/time_statistics.csv")

print("\n" + "=" * 50)
print("STATISTICAL ANALYSIS COMPLETED!")
print("Five graphs saved in the graphs folder.")
print("Statistical tables saved in the data folder.")
print("=" * 50)
