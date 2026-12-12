# ✈️ FlightInsight

### Flight Delay Probability Predictor Using Bayes' Theorem

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Statistics](https://img.shields.io/badge/Statistics-Bayesian_Probability-4338CA?style=for-the-badge)
![Deployment](https://img.shields.io/badge/Deployment-Streamlit_Cloud-2563EB?style=for-the-badge)

**Historical Aviation Intelligence | Bayesian Probability | Interactive Data Analytics**

[🚀 Launch Live Dashboard](https://flightinsight-demonstrator.streamlit.app/)

---

## 📌 Project Overview

FlightInsight is an interactive aviation analytics and flight delay probability prediction system developed as part of a university Probability and Statistics project at Air University.

The application uses historical flight and weather records from the NYC Flights 2013 dataset to estimate the probability of departure delays based on selected airline, weather conditions, and departure time categories.

By combining Bayes' Theorem, descriptive statistics, conditional probability, probability distributions, and statistical model evaluation, FlightInsight demonstrates how mathematical and statistical concepts can be applied to real-world aviation problems.

The application features a modern aviation-inspired dashboard with a deep indigo and electric-blue visual identity, interactive visualizations, responsive layouts, and intuitive navigation.

---

## 🎯 Project Objectives

- Apply Bayes' Theorem to a real-world aviation problem.
- Estimate conditional flight delay probabilities using historical observations.
- Analyze the relationship between flight delays, airlines, weather, and departure times.
- Demonstrate descriptive and inferential statistical concepts.
- Visualize discrete and empirical probability distributions.
- Evaluate the reliability of probabilistic predictions.
- Present complex statistical information through an accessible, responsive dashboard.

---

## 🌐 Live Application

**Access FlightInsight here:**

https://flightinsight-demonstrator.streamlit.app/

The application is deployed using Streamlit Community Cloud and can be accessed directly through a web browser without installing Python or downloading the source code.

---

## 📊 Dataset

FlightInsight uses the publicly available NYC Flights 2013 dataset.

The dataset contains historical flight departure information and associated weather observations from three major New York City airports.

| Airport Code | Airport |
|---|---|
| JFK | John F. Kennedy International Airport |
| LGA | LaGuardia Airport |
| EWR | Newark Liberty International Airport |

### Dataset Summary

| Metric | Value |
|---|---:|
| Historical year | 2013 |
| Original flight records | 336,776 |
| Cleaned flight records | 327,150 |
| Delayed flights | 72,590 |
| Not-delayed flights | 254,560 |
| Overall delay rate | 22.19% |
| Average departure delay | 12.64 minutes |
| Delay classification | Departure delay ≥ 15 minutes |

**Dataset source:** [NYC Flights 2013](https://github.com/tidyverse/nycflights13)

---

## ✨ Key Features

### 1. Aviation Operations Overview

- Historical flight statistics.
- Key performance indicators.
- Delayed versus not-delayed flight distribution.
- Airport and dataset information.
- Modern aviation-inspired visual presentation.

### 2. Bayesian Flight Predictor

- Airline selection.
- Weather condition selection.
- Departure time category selection.
- Conditional delay probability estimation.
- Complementary probability of no delay.
- Visual probability gauge.
- Delay risk classification.
- Bayesian calculation breakdown.

### 3. Statistical Analysis

- Mean, median, and mode.
- Variance and standard deviation.
- Frequency distributions.
- Airline-related analysis.
- Weather-related analysis.
- Departure time comparisons.
- Random sampling analysis.

### 4. Probability Distributions

- Bernoulli distribution.
- Binomial distribution.
- Probability Mass Function (PMF).
- Empirical Probability Density Function (PDF) approximation.
- Cumulative Distribution Function (CDF).
- Mathematical explanations and visualizations.

### 5. Model Evaluation

- Classification accuracy.
- Prediction coverage.
- Brier score.
- Baseline comparison.
- Chronological training and testing split.
- Chi-square test of independence.
- Statistical interpretation and limitations.

### 6. About Project

- Project objectives.
- Dataset information.
- Statistical methodology.
- Technology stack.
- Academic information.
- Project limitations and references.

---

## 🧮 Mathematical Foundation

The core prediction mechanism is based on Bayes' Theorem:

$$
P(D \mid E) = \frac{P(E \mid D)P(D)}{P(E)}
$$

Where:

| Symbol | Description |
|---|---|
| $D$ | Event that a flight is delayed |
| $E$ | Selected evidence or flight conditions |
| $P(D)$ | Prior probability of a flight delay |
| $P(E \mid D)$ | Likelihood of the evidence given a delay |
| $P(E)$ | Probability of observing the evidence |
| $P(D \mid E)$ | Posterior probability of a delay given the evidence |

The probability of a flight not being delayed is calculated using the complement rule:

$$
P(D^c \mid E) = 1-P(D \mid E)
$$

This approach allows FlightInsight to estimate delay probabilities using historical statistical evidence.

---

## 📈 Model Performance

The original statistical model was evaluated using a chronological training and testing split.

| Evaluation Metric | Result |
|---|---:|
| Training records | 245,373 |
| Testing records | 81,777 |
| Classification accuracy | 80.65% |
| Prediction coverage | 99.88% |
| Model Brier score | 0.1482 |
| Baseline Brier score | 0.1588 |

The lower Brier score compared with the baseline indicates an improvement in probabilistic prediction performance on the evaluated historical test records.

These results represent historical model evaluation and do not guarantee equivalent performance on current or future flights.

---

## 🔄 Project Methodology

```mermaid
flowchart TD
    A[NYC Flights 2013 Dataset] --> B[Data Loading]
    B --> C[Data Cleaning and Preprocessing]
    C --> D[Flight and Weather Data Preparation]
    D --> E[Feature Categorization]
    E --> F[Descriptive Statistical Analysis]
    E --> G[Chronological Train-Test Split]
    E --> H[Probability Distributions]
    G --> I[Bayesian Probability Model]
    I --> J[Flight Delay Prediction]
    I --> K[Model Evaluation]
    F --> L[FlightInsight Dashboard]
    H --> L
    J --> L
    K --> L
```

---

## 🎨 Dashboard Design

The FlightInsight interface is designed around a premium aviation command-center aesthetic.

### Design Highlights

- Deep midnight-blue and indigo color palette.
- Electric royal-blue accents.
- Aviation-inspired visual elements.
- Collapsible sidebar navigation.
- Responsive dashboard layouts for laptops and mobile devices.
- Organized statistical visualizations.
- Consistent typography and card-based components.
- Clear mathematical explanations.
- Improved chart spacing, legends, and readability.

The frontend redesign focuses exclusively on presentation and user experience while preserving the original statistical methodology.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Streamlit | Interactive dashboard framework |
| Pandas | Data manipulation and preprocessing |
| NumPy | Numerical computations |
| SciPy | Statistical calculations and tests |
| Matplotlib | Statistical visualizations |
| Plotly | Interactive data visualizations, where implemented |
| NYCFlights13 | Historical aviation dataset |
| HTML & CSS | Custom interface styling |
| Git | Version control |
| GitHub | Source code hosting and collaboration |
| Streamlit Community Cloud | Application deployment |

---

## 📂 Project Structure

```text
flightinsight/
│
├── .streamlit/
│   └── config.toml
│
├── app.py
├── bayes.py
├── load_data.py
├── prepare_data.py
├── statistical_analysis.py
├── distributions.py
│
├── ui_components.py
├── styles.css
│
├── airline_statistics.csv
├── binomial_distribution.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

### File Descriptions

| File | Description |
|---|---|
| app.py | Main Streamlit application and dashboard navigation |
| bayes.py | Bayesian probability calculations |
| load_data.py | Historical dataset loading |
| prepare_data.py | Data cleaning and preprocessing |
| statistical_analysis.py | Descriptive statistics and statistical analysis |
| distributions.py | Probability distribution calculations and visualizations |
| ui_components.py | Reusable dashboard interface components |
| styles.css | Custom dashboard styling and responsive layouts |
| config.toml | Streamlit theme configuration |
| requirements.txt | Python project dependencies |
| .gitignore | Local file and environment exclusions |

Generated data and graph directories may be created during application initialization.

---

## 💻 Installation and Local Setup

### Prerequisites

- Python 3.12 recommended.
- Git.
- A terminal or command prompt.
- Internet connection for initial dependency installation.

### Step 1 — Clone the Repository

```bash
git clone https://github.com/fatimabukhari498-collab/flightinsight.git
cd flightinsight
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3 — Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Windows Git Bash:**

```bash
source .venv/Scripts/activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Step 4 — Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 5 — Run the Application

```bash
python -m streamlit run app.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

The initial startup may take longer if the application needs to generate the required datasets and statistical graphs.

---

## 🚀 Deployment

FlightInsight is hosted using Streamlit Community Cloud.

Deployment workflow:

1. Application source code is maintained on GitHub.
2. Streamlit retrieves the source code and installs the required dependencies.
3. The application initializes its required data and visualizations.
4. The dashboard becomes accessible through its public URL.

Updates pushed to the connected deployment branch can automatically trigger an application redeployment.

---

## 📱 Responsive User Experience

FlightInsight is designed to provide an accessible experience across different screen sizes.

### Laptop and Desktop

- Multi-column analytical layouts.
- Collapsible sidebar navigation.
- Interactive charts.
- Organized dashboard cards.

### Mobile Devices

- Compact navigation.
- Vertically arranged content.
- Responsive chart containers.
- Accessible input controls.
- Readable statistical results.

---

## ⚠️ Project Limitations

- The application uses historical flight records from 2013.
- The dataset is limited to three major New York City airports.
- The system does not use real-time flight or weather information.
- Predictions depend on the historical frequency of matching conditions.
- Some input combinations may have insufficient historical observations.
- The model does not account for every operational factor affecting flight delays.
- Historical statistical associations do not necessarily establish causation.

FlightInsight is intended for educational and analytical purposes rather than operational aviation decision-making.

---

## 🔮 Future Enhancements

Potential future improvements include:

- Integration with more recent historical flight datasets.
- Additional airport and airline coverage.
- Real-time aviation and weather API integration.
- Advanced probabilistic prediction techniques.
- Expanded model evaluation.
- Additional interactive statistical visualizations.

These enhancements are proposed future directions and are not part of the current implementation.

---

## 🎓 Academic Information

| Field | Details |
|---|---|
| University | Air University |
| Course | Probability and Statistics |
| Group | 06 |
| Project | FlightInsight |
| Domain | Aviation Analytics and Bayesian Probability |
| Application Type | Interactive Statistical Dashboard |

This project demonstrates the practical application of probability and statistical concepts through software development, historical data analysis, mathematical modeling, and interactive visualization.

---

## 📚 References

- [NYC Flights 2013 Dataset](https://github.com/tidyverse/nycflights13)
- [Python Documentation](https://docs.python.org/3/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [NumPy Documentation](https://numpy.org/doc/)
- [SciPy Documentation](https://docs.scipy.org/doc/scipy/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Plotly Python Documentation](https://plotly.com/python/)

---

## 🤝 Contributions

FlightInsight was developed as a collaborative academic project combining statistical analysis, Bayesian probability modeling, application development, data visualization, frontend design, and cloud deployment.
Group Members : Fatima Bukhari | Urwa Asif | Isbah Zainab | Maira

---

## ⭐ Acknowledgments

Special acknowledgment to Air University and the course instructors for providing the opportunity to apply probability and statistical concepts to a practical aviation analytics problem.

---

**FlightInsight — Transforming historical flight data into meaningful statistical insights.**

Developed by Group 06 | Air University | Probability & Statistics
