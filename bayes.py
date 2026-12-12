import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency


# 1. Load and split historical data
def load_dataset():
    df = pd.read_csv(
        "data/flights_cleaned.csv",
        parse_dates=["Flight_Date"]
    )
    return df


def split_dataset(df):
    training = df[
        df["Flight_Date"].dt.month <= 9
    ].copy()

    testing = df[
        df["Flight_Date"].dt.month >= 10
    ].copy()

    return training, testing


# 2. Bayesian probability function
def calculate_bayes(
    df,
    airline="All",
    weather="All",
    time_category="All"
):
    # Total flights
    n = len(df)

    if n == 0:
        return None

    # Total delayed flights
    d = int(df["Delay_Status"].sum())

    # Select evidence
    mask = pd.Series(True, index=df.index)

    if airline != "All":
        mask &= df["Airline"] == airline

    if weather != "All":
        mask &= df["Weather"] == weather

    if time_category != "All":
        mask &= df["Time_Category"] == time_category

    # Flights matching evidence
    matching = df[mask]

    e = len(matching)

    # Delayed flights matching evidence
    de = int(matching["Delay_Status"].sum())

    # Handle insufficient data
    if e < 20:
        return None

    # Prior probability P(D)
    prior = d / n

    # Evidence probability P(E)
    evidence = e / n

    # Likelihood P(E|D)
    likelihood = de / d if d > 0 else 0

    # Bayes' Theorem
    posterior = (
        likelihood * prior
    ) / evidence

    # Probability of not being delayed
    on_time = 1 - posterior

    # Return all mathematical results
    return {
        "total_flights": n,
        "delayed_flights": d,
        "matching_flights": e,
        "matching_delayed": de,
        "prior": prior,
        "evidence": evidence,
        "likelihood": likelihood,
        "posterior": posterior,
        "on_time": on_time
    }


# 3. Independence analysis
def independence_test(df):

    table = pd.crosstab(
        df["Weather"],
        df["Delay_Status"]
    )

    chi2, p_value, dof, expected = (
        chi2_contingency(table)
    )

    return table, chi2, p_value, dof


# 4. Evaluate the prediction engine
def evaluate_model(training, testing):

    features = [
        "Airline",
        "Weather",
        "Time_Category"
    ]

    # Calculate probabilities from training data
    rates = training.groupby(features)[
        "Delay_Status"
    ].agg(["count", "mean"]).reset_index()

    rates = rates[rates["count"] >= 20]

    rates = rates.rename(columns={
        "mean": "Predicted_Probability"
    })

    # Apply probabilities to unseen test data
    results = testing.merge(
        rates,
        on=features,
        how="left"
    )

    valid = results.dropna(
        subset=["Predicted_Probability"]
    ).copy()

    if len(valid) == 0:
        return None

    # Convert probabilities to classifications
    valid["Prediction"] = (
        valid["Predicted_Probability"] >= 0.5
    ).astype(int)

    # Classification accuracy
    accuracy = (
        valid["Prediction"] ==
        valid["Delay_Status"]
    ).mean()

    # Brier score
    brier = np.mean(
        (
            valid["Predicted_Probability"] -
            valid["Delay_Status"]
        ) ** 2
    )

    # Baseline probability
    baseline = training["Delay_Status"].mean()

    baseline_brier = np.mean(
        (baseline - valid["Delay_Status"]) ** 2
    )

    coverage = len(valid) / len(testing)

    return {
        "training_records": len(training),
        "testing_records": len(testing),
        "evaluated_records": len(valid),
        "accuracy": accuracy,
        "brier_score": brier,
        "baseline_brier": baseline_brier,
        "coverage": coverage
    }


# 5. Execute demonstration
if __name__ == "__main__":

    df = load_dataset()

    training, testing = split_dataset(df)

    print("=" * 50)
    print("BAYESIAN FLIGHT DELAY PREDICTOR")
    print("=" * 50)

    print("Training records:", len(training))
    print("Testing records:", len(testing))

    # Example prediction
    result = calculate_bayes(
        training,
        airline="All",
        weather="Precipitation",
        time_category="Evening"
    )

    print("\nSELECTED CONDITIONS")
    print("Airline: All")
    print("Weather: Precipitation")
    print("Departure: Evening")

    if result is not None:

        print("\nBAYESIAN CALCULATIONS")

        print("Total flights:",
              result["total_flights"])

        print("Total delayed:",
              result["delayed_flights"])

        print("Matching flights:",
              result["matching_flights"])

        print("Matching delayed:",
              result["matching_delayed"])

        print("Prior P(D):",
              round(result["prior"], 4))

        print("Evidence P(E):",
              round(result["evidence"], 4))

        print("Likelihood P(E|D):",
              round(result["likelihood"], 4))

        print("\nPosterior P(D|E):",
              round(result["posterior"], 4))

        print("Delay probability:",
              round(result["posterior"] * 100, 2),
              "%")

        print("On-time probability:",
              round(result["on_time"] * 100, 2),
              "%")

    else:
        print("Insufficient historical data.")

    # Independence analysis
    table, chi2, p_value, dof = (
        independence_test(training)
    )

    print("\nINDEPENDENCE ANALYSIS")
    print(table)

    print("Chi-square statistic:",
          round(chi2, 4))

    print("P-value:", p_value)

    print("Degrees of freedom:", dof)

    if p_value < 0.05:
        print("Evidence of association between")
        print("weather and flight delay.")
    else:
        print("Insufficient evidence of association.")

    # Model evaluation
    metrics = evaluate_model(training, testing)

    print("\nMODEL EVALUATION")

    if metrics is not None:
        for key, value in metrics.items():
            print(key, ":", round(value, 4))

    print("\nBAYESIAN ANALYSIS COMPLETED!")
