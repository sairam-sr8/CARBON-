# Carbon Budget Controller - AI Enhanced 🤖🌱

A powerful AI-enhanced app that turns your monthly activity data (electricity, fuels, freight) into CO₂e, compares it with a monthly carbon budget, and uses advanced NLP algorithms to provide intelligent insights and recommendations.

## Features

### Core Carbon Analytics
- **Data Processing**: Upload CSV files for activity data, emission factors, and budgets
- **CO₂e Calculations**: Automatic conversion of activity data to carbon emissions
- **Budget Tracking**: Variance analysis against monthly carbon targets
- **Visualizations**: Interactive charts and gauges for budget performance
- **Action Recommendations**: Specific reduction targets and quick win suggestions
- **PDF Reports**: One-page executive reports for monthly reviews

### 🤖 AI-Enhanced Features
- **Smart Report Generation**: TextRank algorithm auto-generates executive summaries
- **Document Analysis**: LDA topic modeling + NER for sustainability report analysis
- **Enhanced Recommendations**: Sentiment analysis + TF-IDF for contextual suggestions
- **Document Search**: Vector space model + cosine similarity for finding relevant initiatives
- **Industry Benchmarking**: Compare performance with industry standards using AI
- **Sentiment Analysis**: Analyze sustainability initiatives and recommendations
- **Topic Modeling**: Discover hidden themes in carbon-related documents

## Quick Start

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the AI-Enhanced Application**
   ```bash
   streamlit run app_enhanced.py
   ```

3. **Upload Sample Data**
   - Use the sample CSV files in the `sample_data/` folder
   - Or create your own following the format examples shown in the app

## Data Format

### Activity Data (activity.csv)
```csv
month,site,source,amount,unit
2025-10,Plant A,electricity,12000,kWh
2025-10,Plant A,diesel,800,liter
2025-10,Network,freight_road,10000,tonne_km
```

### Emission Factors (emission_factors.csv)
```csv
source,unit,ef_kgco2e_per_unit
electricity,kWh,0.50
diesel,liter,2.68
freight_road,tonne_km,0.062
```

### Budget Data (budget.csv)
```csv
month,site,carbon_budget_tco2e
2025-10,Company,8.0
```

## Example Calculation

Based on the sample data:
- **Electricity**: 12,000 kWh × 0.50 kgCO₂e/kWh = 6.000 tCO₂e
- **Diesel**: 800 L × 2.68 kgCO₂e/L = 2.144 tCO₂e  
- **Road Freight**: 10,000 tonne-km × 0.062 kgCO₂e/tonne-km = 0.620 tCO₂e
- **Total**: 8.764 tCO₂e
- **Budget**: 8.000 tCO₂e
- **Variance**: +0.764 tCO₂e (unfavorable)

## Action Recommendations

The app provides specific reduction targets:
- **Electricity**: Reduce ~1,528 kWh next month
- **Diesel**: Optimize routes and vehicle efficiency
- **Freight**: Consider mode switching and consolidation

## File Structure

```
carbon-budget-controller/
├── app.py                 # Original Streamlit application
├── app_enhanced.py        # AI-enhanced Streamlit application
├── carbon_calculator.py   # Core calculation logic
├── nlp_features.py        # AI/NLP algorithms implementation
├── pdf_report.py         # PDF report generation
├── requirements.txt      # Python dependencies (including NLP libraries)
├── sample_data/          # Example CSV files and sustainability reports
│   ├── activity.csv
│   ├── emission_factors.csv
│   ├── budget.csv
│   ├── sustainability_report_1.txt
│   ├── sustainability_report_2.txt
│   ├── sustainability_report_3.txt
│   ├── comprehensive_sustainability_report.txt
│   ├── energy_efficiency_initiatives.txt
│   └── transportation_sustainability.txt
└── README.md            # This file
```

## Usage

### Basic Usage
1. **Upload Data**: Use the sidebar to upload your three CSV files
2. **View Dashboard**: See executive summary with key metrics
3. **Analyze Performance**: Review budget gauge and variance analysis
4. **Identify Drivers**: Check top 5 emission sources
5. **Get Actions**: Review specific reduction recommendations
6. **Export Reports**: Download CSV data or generate PDF reports

### 🤖 AI-Enhanced Usage
1. **Upload Sustainability Documents**: Add TXT files for AI analysis (use sample files in `sample_data/`)
2. **AI Smart Reports**: Get auto-generated executive summaries
3. **Document Analysis**: Extract entities and topics from reports
4. **Enhanced Recommendations**: Get AI-powered action suggestions
5. **Document Search**: Find similar sustainability initiatives
6. **Industry Benchmarking**: Compare with AI-analyzed industry standards
7. **Sentiment Analysis**: Understand recommendation effectiveness

**Sample Sustainability Documents to Test:**
- `comprehensive_sustainability_report.txt` - Full sustainability report with multiple topics
- `energy_efficiency_initiatives.txt` - Focused energy management document
- `transportation_sustainability.txt` - Transportation and fleet optimization report

## Technical Details

- **Backend**: Python with Pandas for data processing
- **Frontend**: Streamlit for rapid web interface
- **Visualizations**: Plotly for interactive charts
- **Reports**: ReportLab for PDF generation
- **Data Format**: CSV-based (upgradeable to database)

### 🤖 AI/NLP Technologies
- **TextRank Algorithm**: Smart report generation and text summarization
- **LDA Topic Modeling**: Discover hidden themes in sustainability documents
- **Named Entity Recognition (NER)**: Extract entities from reports using spaCy
- **TF-IDF Vectorization**: Document similarity and recommendation enhancement
- **Cosine Similarity**: Document search and industry benchmarking
- **Sentiment Analysis**: Analyze recommendation effectiveness using NLTK
- **Vector Space Model**: Advanced document retrieval and search

## Support

For questions or issues, check the data format requirements in the app interface or review the sample data files provided.
