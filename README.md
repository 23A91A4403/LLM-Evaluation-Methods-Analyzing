# LLM Evaluation Pipeline Analysis

This project implements a robust evaluation pipeline to compare rule-based metrics (ROUGE, BLEU, BERTScore) with model-based evaluation (LLM-as-a-judge).

## Project Structure

- `evaluation_analysis.ipynb`: Main Jupyter Notebook with detailed analysis and visualizations.
- `run_analysis.py`: Python script to execute the evaluation pipeline and generate results.
- `generate_data.py`: Script to generate the 100-sample synthetic dataset.
- `generate_human_labels.py`: Script to generate the 30-sample human preference ground truth.
- `data/`: Contains `dataset.json` and `human_labels.csv`.
- `results/`: Contains generated analysis results in JSON format.
- `Dockerfile` & `docker-compose.yml`: For containerized execution.

## Getting Started

### Using Docker (Recommended)

To run the full analysis environment with JupyterLab:

1. Ensure you have Docker and Docker Compose installed.
2. Run the following command:
   ```bash
   docker-compose up
   ```
3. Open the URL provided in the terminal (usually `http://localhost:8888`).
4. Run the `evaluation_analysis.ipynb` notebook.

### Local Installation

If you prefer to run locally:

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate the data:
   ```bash
   python generate_data.py
   python generate_human_labels.py
   ```
3. Run the analysis:
   ```bash
   python run_analysis.py
   ```
4. Explore the results in the `results/` directory or the notebook.

## Key Features

- **Rule-Based Metrics**: Implementation of ROUGE, BLEU, and BERTScore.
- **LLM-as-a-Judge**: Pointwise and Pairwise evaluation with prompt-based scoring and JSON parsing.
- **Correlation Analysis**: Spearman's rank correlation between automated metrics and human labels.
- **Bias Detection**: Quantitative analysis of verbosity bias in LLM judges.
- **Failure Mode Analysis**: Identification of cases where automated metrics disagree with human judgment.
