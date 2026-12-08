# Sentiment Analysis

A lightweight command-line sentiment classifier powered by a pretrained
Hugging Face model. It classifies text as **positive**, **negative**, or
**neutral** without training a project-specific model.

## Demo

This GIF shows the project running with the actual classifier:

![Sentiment analysis CLI demo](assets/sentiment_analysis_demo.gif)

## Requirements

- Python 3.10 or later
- PyTorch
- Hugging Face Transformers
- Internet access on the first run to download the model

## Setup

Create and activate a virtual environment, then install the project
dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Usage

Pass the text to classify as a quoted command-line argument:

```bash
python sentiment_analysis.py "I love this product! It works perfectly."
```

The program prints the most likely label and the model's confidence score.
For example:

```text
Sentiment: Positive (confidence: 98.8%)
```

The confidence is the model's score for its highest-ranked label; it is not a
calibrated probability.

## Model

The classifier uses
[`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
through Transformers' `sentiment-analysis` pipeline. The model files are
downloaded and cached by Hugging Face on first use; subsequent runs can use the
local cache.
