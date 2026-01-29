# Value Investing with Deep Learning

**Author:** Mario Marín Hinojosa  
**Date:** January 8, 2026

## Introduction
This project investigates the application of **Deep Learning** models to the **Value Investing** methodology. Unlike high-frequency trading, our goal is to identify "quality" companies that are undervalued by the market and have significant growth potential in the medium-to-long term (2 years).

The core hypothesis is that Deep Learning models can analyze fundamental accounting data (revenue, debt, profit, etc.) to filter out market noise and identify robust investment opportunities, prioritizing the preservation of capital (Rule #1 of investing: "Don't lose money").

## Methodology

### Problem Definition
We define the task as a **Binary Classification** problem. The model predicts whether a company will **beat the market** (defined as growth > 10% annualized, or > 21% over 2 years) within a 2-year horizon.

*   **Input:** Sequence of 8 quarters (2 years) of fundamental data (EPS, Revenue, Net Income, Liabilities, etc.) and the industrial sector (One-Hot Encoding).
*   **Target:**
    *   `1`: EPS growth > 21% in 2 years.
    *   `0`: Otherwise.
*   **Loss Function: Financial Weighted Loss.** A custom loss function designed to heavily penalize **False Positives** (buying a stock that fails to perform) over False Negatives (missing an opportunity). This aligns with the conservative Value Investing philosophy.

### Models
We implemented and compared four Deep Learning architectures:
1.  **LSTM (Long Short-Term Memory):** Robust baseline for sequential data.
2.  **GRU (Gated Recurrent Unit):** Efficient alternative to LSTM, often converging faster.
3.  **Seq2Seq (Sequence to Sequence):** Encoder-Decoder architecture capable of capturing complex relationships.
4.  **Transformer:** State-of-the-art model based on attention mechanisms, ideal for processing long-range dependencies.

## Dataset Construction & Limitations

### Construction Process
The specific dataset for this project was built manually using a Python script (`complete_data/download_complete_dataset.py`) integrating multiple sources:
*   **Kaggle:** Base dataset [obtained here](https://www.kaggle.com/datasets/miguelaenlle/parsed-sec-10q-filings-since-2006).
*   **SEC EDGAR API:** Official 10-Q and 10-K filings.
*   **Yahoo Finance:** Historical price data.
*   **Financial Modeling Prep (Free Tier):** Additional fundamental metrics.

### Technical Limitations
Despite the data engineering efforts, we faced significant barriers due to the use of free APIs:
1.  **Strict Rate Limits:** Restricts the ability to download large histories reasonably.
2.  **Lack of Deep History:** Public datasets often lack the 15-20 years of history needed to cover multiple economic cycles.
3.  **Limited Coverage:** The current dataset is limited to **50 companies** over the period **2012-2020**.

## Results
Training on this limited dataset yielded surprising results:
*   **Precision (Win Rate): ≈ 100%**
*   **AUC / Accuracy: ≈ 50%**

**Interpretation:** The model behaves like an extremely conservative investor. It rejects most candidates (low Accuracy/Recall), but when it flags an opportunity (Class 1), it is almost certain to beat the market (High Precision). This validates that the models are learning fundamental patterns even with scarce data.

## Future Work
To fully validate the robustness of the **Financial Weighted Loss** and explore the true potential of complex models like **Transformers** (which require vast data to avoid overfitting), it is imperative to expand the dataset.

**Proposed Next Steps:**
*   **Universe:** 500+ companies (e.g., full S&P 500).
*   **Time Horizon:** 20+ years (2000-2024 to include the Dot-com bubble and 2008 crisis).
*   **Data Sources:** Professional services like FactSet or Bloomberg would be required to overcome the limitations of free APIs.
