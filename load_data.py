import pandas as pd
from nycflights13 import flights, weather, airlines

print("Flight dataset loaded successfully!")

print("\nTotal flight records:")
print(len(flights))

print("\nFirst five flight records:")
print(flights.head())

print("\nAvailable flight columns:")
print(flights.columns.tolist())

print("\nWeather dataset:")
print(weather.head())

print("\nAirline dataset:")
print(airlines.head())
