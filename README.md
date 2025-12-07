Portfolio Advisor

This project is an interactive financial analysis tool that combines quantitative stock evaluation with an LLM-based explanation layer.
Users can analyze their portfolio, view technical indicators, compare stocks, and ask the system for logical explanations.

Features:

- Portfolio overview with price charts, indicators, and sector allocation
- Multi-horizon trend evaluation (5–60 days)
- Rolling accuracy and cumulative return visualizations
- Quantitative scoring-based stock recommendations

LLM explanations for:

- Why a stock was recommended
- How a score was computed
- Any question about portfolio metrics
- Two-stock comparison mode
- Editable portfolio.json directly from the UI
- Supported by 15 years of historical stock data

Installation
1. Clone the repository
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

2. Create and activate environment
conda create -n portfolio-advisor python=3.10
conda activate portfolio-advisor

3. Install dependencies
pip install -r requirements.txt

4. Add your Anthropic API key
export ANTHROPIC_API_KEY="your_key_here"

5. Download data
python -m src.data_ingestion
python -m src.data_processing

6. Run the application
streamlit run streamlit_app.py


Demo Video link

https://www.youtube.com/watch?v=t6yh_RA_Zf8
