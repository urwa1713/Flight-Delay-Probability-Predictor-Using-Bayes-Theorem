import pandas as pd
import numpy as np
from pathlib import Path
from nycflights13 import flights, weather, airlines

print("Starting data preprocessing...")

# 1. Copy the original datasets
df = flights.copy()
weather_df = weather.copy()

print("Original flight records:", len(df))

# 2. Convert timestamps
df["time_hour"] = pd.to_datetime(
    df["time_hour"], utc=True
)

weather_df["time_hour"] = pd.to_datetime(
    weather_df["time_hour"], utc=True
)

# 3. Use weather from the previous scheduled hour
df["weather_hour"] = (
    df["time_hour"] - pd.Timedelta(hours=1)
)

# 4. Select required weather columns
weather_df = weather_df[
    ["origin", "time_hour", "precip",
     "visib", "wind_speed"]
].rename(columns={"time_hour": "weather_hour"})

weather_df = weather_df.drop_duplicates(
    subset=["origin", "weather_hour"]
)

# 5. Merge flight and weather datasets
df = df.merge(
    weather_df,
    on=["origin", "weather_hour"],
    how="left",
    validate="many_to_one"
)

# 6. Merge airline names
df = df.merge(
    airlines,
    on="carrier",
    how="left",
    validate="many_to_one"
)

# 7. Remove missing essential values
df = df.dropna(subset=[
    "dep_delay",
    "precip",
    "visib",
    "wind_speed",
    "name",
    "hour"
]).copy()

# 8. Remove invalid weather measurements
df = df[
    (df["wind_speed"] >= 0) &
    (df["wind_speed"] <= 150) &
    (df["precip"] >= 0) &
    (df["visib"] >= 0)
].copy()

# 9. Classify weather conditions
conditions = [
    df["visib"] < 3,
    df["precip"] > 0,
    df["wind_speed"] >= 20
]

categories = [
    "Low Visibility",
    "Precipitation",
    "Windy"
]

df["Weather"] = np.select(
    conditions,
    categories,
    default="Other / Fair"
)

# 10. Classify departure times
def classify_time(hour):
    if 6 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 17:
        return "Afternoon"
    elif 17 <= hour < 21:
        return "Evening"
    else:
        return "Night"

df["Time_Category"] = df["hour"].apply(
    classify_time
)

# 11. Define delayed flights
df["Delay_Status"] = (
    df["dep_delay"] >= 15
).astype(int)

# 12. Create flight date
df["Flight_Date"] = pd.to_datetime(
    df[["year", "month", "day"]]
)

# 13. Rename columns
df = df.rename(columns={
    "name": "Airline",
    "dep_delay": "Delay_Minutes",
    "origin": "Airport",
    "dest": "Destination",
    "sched_dep_time": "Scheduled_Departure"
})

# 14. Select final columns
df = df[[
    "Flight_Date",
    "Airline",
    "Airport",
    "Destination",
    "Scheduled_Departure",
    "Weather",
    "Time_Category",
    "Delay_Minutes",
    "Delay_Status",
    "precip",
    "visib",
    "wind_speed"
]]

# 15. Save the cleaned dataset
Path("data").mkdir(exist_ok=True)

df.to_csv(
    "data/flights_cleaned.csv",
    index=False
)

# 16. Display results
print("\nDATA CLEANING COMPLETED!")
print("-" * 40)

print("Original records:", len(flights))
print("Cleaned records:", len(df))
print("Excluded records:", len(flights) - len(df))

print("\nDelayed flights:",
      df["Delay_Status"].sum())

print("On-time flights:",
      (df["Delay_Status"] == 0).sum())

print("\nOverall delay percentage:",
      round(df["Delay_Status"].mean() * 100, 2))

print("\nWeather frequency:")
print(df["Weather"].value_counts())

print("\nDeparture time frequency:")
print(df["Time_Category"].value_counts())

print("\nFirst five cleaned records:")
print(df.head())

print("\nDataset saved to:")
print("data/flights_cleaned.csv")
