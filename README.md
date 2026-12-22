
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

    netflix-dashboard/
    ├── app.py
    ├── netflix_artwork_personalization_data.csv
    ├── requirements.txt
    └── README.md

## Getting Started

Clone the repository:

```bash
git clone https://github.com/Sid-cdUT/netflix-dashboard.git
cd netflix-dashboard
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

The dashboard is designed to run locally. A publicly hosted
demo is not currently provided.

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
- Observed associations do not establish causation or validated
  churn prediction performance.
- Business recommendations require controlled experiments and
  real-world validation before implementation.

## Contributors

Academic team project by Sid and Jovan.

## Disclaimer

This is an independent academic project created for educational
purposes. It is not affiliated with, endorsed by, or commissioned
by Netflix.
