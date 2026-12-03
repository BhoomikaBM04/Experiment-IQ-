ExperimentIQ – Intelligent A/B Testing Simulator

Project Overview

ExperimentIQ is a web-based A/B Testing Simulator that helps users compare two versions of a website or application using statistical analysis.

It helps determine which version performs better based on visitor and conversion data instead of assumptions.

Objectives

- Compare Version A and Version B.
- Calculate conversion rates.
- Perform statistical significance testing.
- Estimate the required sample size.
- Visualise experiment results.
- Maintain experiment history.

Features

1. Experiment Creation – Create experiments and define two versions.
2. Data Simulation – Generate sample visitor and conversion data.
3. CSV Upload – Upload experiment data using CSV files.
4. Manual Data Entry – Enter visitor and conversion counts manually.
5. Conversion Rate Calculation – Calculate the conversion percentage.
6. Statistical Significance Testing – Analyse whether the observed difference is statistically significant.
7. Sample Size Planner – Estimate the number of visitors required for an experiment.
8. Interactive Charts – Compare results using graphs.
9. Traffic Imbalance Warning – Identify large differences in visitor counts.
10. Experiment History – Save and review previous analyses.
11. CSV Export – Export experiment history.

Technologies Used

- Python – Main programming language
- Streamlit – Web application interface
- NumPy – Numerical calculations and data simulation
- Pandas – Data processing and CSV handling
- SciPy – Statistical significance testing
- Plotly – Interactive charts
- SQLite – Database for experiment history

How It Works

1. Create an experiment.
2. Enter data manually, upload a CSV file, or simulate data.
3. Calculate the conversion rates of both versions.
4. Perform statistical significance testing.
5. View graphs and analysis results.
6. Receive a recommendation based on the results.
7. Save and export experiment history.

Installation and Execution

1. Clone the repository

git clone https://github.com/BhoomikaBM04/Experiment-IQ-.git

2. Open the project folder

cd Experiment-IQ-

3. Install dependencies

pip install -r requirements.txt

4. Run the application

python -m streamlit run app.py

5. Open in browser

http://localhost:8501

Example

Suppose an experiment has the following results:

Version| Visitors| Conversions| Conversion Rate
A| 1000| 100| 10%
B| 1000| 140| 14%

ExperimentIQ analyses the results using statistical testing before recommending a winner.

Future Enhancements

- Advanced bias and anomaly detection
- Segment-based analysis
- Business impact calculator
- Early stopping warnings
- Live website integration

Team Members

- Bhoomika M
- Deeksha Pai
- Poorvi Raj
- Bhoomika B M

Conclusion

ExperimentIQ makes A/B testing easier by combining data simulation, statistical analysis, visualisation and experiment management in one platform.
