
# Netflix Artwork Personalization — Analytics Dashboard

An interactive business intelligence dashboard exploring artwork
personalization, audience engagement, click-through rates (CTR),
and subscriber retention using synthetic impression data.

Developed as part of CS 329E at the University of Texas at Austin
during Spring 2026.

## Project Overview

This project explores how artwork characteristics, audience
segmentation, genre matching, and artwork variants relate to
customer engagement and retention.

The dashboard transforms raw data into interactive visualizations,
performance indicators, and actionable business recommendations.

## Dashboard Preview

### Dashboard Overview

![Dashboard Overview](screenshots/dashboard-overview.png)

Interactive KPIs, filtering controls, and artwork performance visualizations.

### Churn Analysis

![Churn Analysis](screenshots/churn-analysis.png)

Exploratory analysis of click-through rates and subscriber retention patterns.

### Audience Segment Analysis

![Audience Segment Analysis](screenshots/segment-analysis.png)

Segment-specific filtering and artwork performance comparisons.

*All visualizations use synthetic data from an academic team project.*

## Features

- Five interactive analytical sections
- Five dynamic KPI cards
- Five global filtering controls
- Interactive Plotly charts, heatmaps, and box plots
- Audience segmentation and drill-down analysis
- CTR calculation and genre-match feature engineering
- Cached data loading for efficient interaction
- Filtered dataset preview and CSV export
- Custom CSS styling

## Dashboard Sections

| Section | Purpose |
|---|---|
| Visual Focus | Compare artwork characteristics across audience segments |
| Churn Signal | Explore engagement differences between active and churned users |
| Genre Match | Compare genre-matched and mismatched impressions |
| Sci-Fi Deep Dive | Investigate artwork preferences among Sci-Fi enthusiasts |
| Variant Analysis | Compare artwork variants and visual focus performance |

## Technology Stack

- Python
- Streamlit
- pandas
- Plotly
- NumPy
- CSS

## Repository Structure

```text
netflix-dashboard/
├── app.py
├── netflix_artwork_personalization_data.csv
├── requirements.txt
├── .gitignore
├── screenshots/
│   ├── dashboard-overview.png
│   ├── churn-analysis.png
│   └── segment-analysis.png
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12 (tested with Python 3.12.10)
- Git

### Clone the Repository

```bash
git clone https://github.com/Sid-cdUT/netflix-dashboard.git
cd netflix-dashboard
```

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Launch the Dashboard

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, typically
http://localhost:8501.

The application was tested locally on Windows using Python 3.12.10.
A publicly hosted demo is not currently provided.

## Dataset and Methodology

The synthetic dataset represents artwork impressions, clicks,
audience segments, title genres, visual focus categories,
artwork variants, engagement, and retention status.

The application uses pandas to calculate CTR, derive genre-match
indicators, filter records, and aggregate performance metrics.
Streamlit and Plotly provide the interactive analytics interface.

## Limitations

- The dataset is synthetic and does not contain actual Netflix
  customer records.
- Findings are descriptive and exploratory.
- Observed associations do not establish causation or demonstrate predictive accuracy for churn.
  churn prediction performance.
- Business recommendations require controlled experiments and
  real-world validation before implementation.

## Contributors

Academic team project by Sid and Jovan.

## Disclaimer

This is an independent academic project created for educational
purposes. It is not affiliated with, endorsed by, or commissioned
by Netflix.
