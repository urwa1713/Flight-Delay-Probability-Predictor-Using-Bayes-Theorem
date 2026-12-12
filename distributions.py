import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binom
from pathlib import Path

# Load cleaned flight dataset
df = pd.read_csv("data/flights_cleaned.csv")

# Create graphs folder if needed
Path("graphs").mkdir(exist_ok=True)

print("=" * 50)
print("PROBABILITY DISTRIBUTIONS")
print("=" * 50)

# ==========================================
# 1. BERNOULLI PROBABILITY DISTRIBUTION
# ==========================================

# Probability of delay
p = df["Delay_Status"].mean()

# Probability of not being delayed
q = 1 - p

print("\nBERNOULLI DISTRIBUTION")
print("P(X = 0):", round(q, 4))
print("P(X = 1):", round(p, 4))

# Expected value and variance
print("Expected Value:", round(p, 4))
print("Variance:", round(p * q, 4))

plt.figure(figsize=(8, 6))

plt.bar(
    [0, 1],
    [q, p],
    color=["#2A9D8F", "#E76F51"],
    width=0.5
)

plt.xticks(
    [0, 1],
    ["Not Delayed (0)", "Delayed (1)"]
)

plt.ylim(0, 1)
plt.ylabel("Probability")
plt.xlabel("Random Variable X")
plt.title("Bernoulli Probability Mass Function")

plt.text(0, q + 0.02, f"{q:.4f}", ha="center")
plt.text(1, p + 0.02, f"{p:.4f}", ha="center")

plt.tight_layout()
plt.savefig("graphs/bernoulli_pmf.png", dpi=200)
plt.close()

# ==========================================
# 2. BINOMIAL PROBABILITY DISTRIBUTION
# ==========================================

# Consider a group of 10 flights
n = 10

# Possible number of delayed flights
k = np.arange(0, n + 1)

# Calculate PMF
probabilities = binom.pmf(k, n, p)

print("\nBINOMIAL DISTRIBUTION")
print("Number of flights:", n)
print("Delay probability:", round(p, 4))

for x, probability in zip(k, probabilities):
    print(f"P(X = {x}): {probability:.6f}")

print("Expected delayed flights:", round(n * p, 4))
print("Variance:", round(n * p * q, 4))

print("Probability of exactly 3 delays:",
      round(binom.pmf(3, n, p), 4))

print("Probability of at least one delay:",
      round(1 - binom.pmf(0, n, p), 4))

plt.figure(figsize=(10, 6))

plt.bar(
    k,
    probabilities,
    color="#457B9D",
    edgecolor="white"
)

plt.xticks(k)
plt.xlabel("Number of Delayed Flights")
plt.ylabel("Probability")
plt.title("Binomial PMF for 10 Flights")

plt.tight_layout()
plt.savefig("graphs/binomial_pmf.png", dpi=200)
plt.close()

# ==========================================
# 3. PROBABILITY DENSITY APPROXIMATION
# ==========================================

# Use positive departure delay durations
positive_delays = df.loc[
    df["Delay_Minutes"] > 0,
    "Delay_Minutes"
]

print("\nPROBABILITY DENSITY ANALYSIS")
print("Positive delay records:",
      len(positive_delays))

print("Mean positive delay:",
      round(positive_delays.mean(), 2))

plt.figure(figsize=(10, 6))

plt.hist(
    positive_delays,
    bins=80,
    density=True,
    color="#457B9D",
    edgecolor="white",
    alpha=0.8
)

plt.xlabel("Positive Delay Duration (Minutes)")
plt.ylabel("Probability Density")
plt.title("Approximate PDF of Positive Flight Delays")

plt.tight_layout()
plt.savefig("graphs/delay_pdf.png", dpi=200)
plt.close()

# ==========================================
# 4. EMPIRICAL CUMULATIVE DISTRIBUTION
# ==========================================

delay = df["Delay_Minutes"]

sorted_delays = np.sort(delay.to_numpy())

cdf = np.arange(
    1, len(sorted_delays) + 1
) / len(sorted_delays)

print("\nCUMULATIVE DISTRIBUTION FUNCTION")

for minutes in [0, 15, 30, 60, 120]:
    probability = (delay <= minutes).mean()

    print(
        f"P(Delay <= {minutes} minutes): "
        f"{probability:.4f}"
    )

plt.figure(figsize=(10, 6))

plt.step(
    sorted_delays,
    cdf,
    where="post",
    color="#2A9D8F",
    linewidth=2
)

plt.xlabel("Departure Delay (Minutes)")
plt.ylabel("Cumulative Probability")
plt.title("Empirical CDF of Flight Delays")
plt.ylim(0, 1.02)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("graphs/delay_cdf.png", dpi=200)
plt.close()

# ==========================================
# 5. SAVE DISTRIBUTION TABLES
# ==========================================

distribution_table = pd.DataFrame({
    "Delayed_Flights": k,
    "Probability": probabilities,
    "Cumulative_Probability": binom.cdf(k, n, p)
})

distribution_table.to_csv(
    "data/binomial_distribution.csv",
    index=False
)

print("\n" + "=" * 50)
print("PROBABILITY DISTRIBUTIONS COMPLETED!")
print("Four new graphs saved in graphs folder.")
print("Distribution table saved in data folder.")
print("=" * 50)
