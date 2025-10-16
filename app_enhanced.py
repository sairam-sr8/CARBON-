import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from carbon_calculator import CarbonCalculator
from nlp_features import (
    SmartReportGenerator, 
    DocumentAnalyzer, 
    EnhancedRecommendations,
    DocumentSearch,
    IndustryBenchmarking
)
import io
import base64
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Carbon Budget Controller - AI Enhanced",
    page_icon="🤖🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .ai-header {
        font-size: 1.8rem;
        font-weight: bold;
        color: #4A90E2;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #2E8B57;
    }
    .ai-card {
        background-color: #e8f4fd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #4A90E2;
    }
    .variance-positive {
        color: #d73027;
        font-weight: bold;
    }
    .variance-negative {
        color: #1a9641;
        font-weight: bold;
    }
    .nlp-feature {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def create_budget_gauge(actual: float, budget: float, title: str):
    """Create a gauge chart for budget vs actual."""
    variance = actual - budget
    variance_pct = (variance / budget) * 100
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = actual,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': budget, 'valueformat': '.3f'},
        gauge = {
            'axis': {'range': [None, budget * 1.5]},
            'bar': {'color': "darkgreen"},
            'steps': [
                {'range': [0, budget], 'color': "lightgray"},
                {'range': [budget, budget * 1.2], 'color': "yellow"},
                {'range': [budget * 1.2, budget * 1.5], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': budget
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig

def create_top_drivers_chart(top_drivers_df: pd.DataFrame):
    """Create a horizontal bar chart for top emission drivers."""
    fig = px.bar(
        top_drivers_df, 
        x='co2e_t', 
        y='source',
        orientation='h',
        title="Top 5 Emission Drivers",
        labels={'co2e_t': 'CO₂e (tonnes)', 'source': 'Source'},
        color='co2e_t',
        color_continuous_scale='RdYlGn_r'
    )
    
    fig.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
    return fig

def create_variance_table(variance_df: pd.DataFrame):
    """Create a styled variance table."""
    styled_df = variance_df.copy()
    styled_df['variance_t'] = styled_df['variance_t'].round(3)
    styled_df['variance_pct'] = styled_df['variance_pct'].round(1)
    
    return styled_df

def main():
    # Header
    st.markdown('<h1 class="main-header">🤖🌱 Carbon Budget Controller - AI Enhanced</h1>', unsafe_allow_html=True)
    
    # Sidebar for file uploads
    st.sidebar.header("📁 Data Upload")
    
    # File upload sections
    st.sidebar.subheader("Carbon Data")
    activity_file = st.sidebar.file_uploader(
        "Upload Activity CSV", 
        type=['csv'],
        help="Format: month, site, source, amount, unit"
    )
    
    emission_factors_file = st.sidebar.file_uploader(
        "Upload Emission Factors CSV", 
        type=['csv'],
        help="Format: source, unit, ef_kgco2e_per_unit"
    )
    
    budget_file = st.sidebar.file_uploader(
        "Upload Budget CSV", 
        type=['csv'],
        help="Format: month, site, carbon_budget_tco2e"
    )
    
    # AI Features Section
    st.sidebar.header("🤖 AI Features")
    
    # Document upload for NLP analysis
    st.sidebar.subheader("Sustainability Documents")
    sustainability_docs = st.sidebar.file_uploader(
        "Upload Sustainability Reports (PDF/TXT)",
        type=['pdf', 'txt'],
        accept_multiple_files=True,
        help="Upload sustainability reports for AI analysis"
    )
    
    # Initialize components
    calculator = CarbonCalculator()
    report_generator = SmartReportGenerator()
    doc_analyzer = DocumentAnalyzer()
    enhanced_recs = EnhancedRecommendations()
    doc_search = DocumentSearch()
    industry_benchmark = IndustryBenchmarking()
    
    # Process data if all files are uploaded
    if all([activity_file, emission_factors_file, budget_file]):
        try:
            # Load data
            activity_df = pd.read_csv(activity_file)
            emission_factors_df = pd.read_csv(emission_factors_file)
            budget_df = pd.read_csv(budget_file)
            
            # Load into calculator
            calculator.load_data(activity_df, emission_factors_df, budget_df)
            
            # Calculate results
            results = calculator.calculate_co2e()
            variance_data = calculator.calculate_variance()
            
            # Get latest month data
            latest_month = variance_data['month'].iloc[-1]
            latest_variance = variance_data.iloc[-1]
            
            # Main dashboard
            st.header("📊 Executive Dashboard")
            
            # Key metrics row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "Actual CO₂e",
                    f"{latest_variance['co2e_t']:.3f} t",
                    delta=f"{latest_variance['variance_t']:.3f} t"
                )
            
            with col2:
                st.metric(
                    "Budget CO₂e",
                    f"{latest_variance['carbon_budget_tco2e']:.3f} t"
                )
            
            with col3:
                variance_class = "variance-negative" if latest_variance['variance_t'] < 0 else "variance-positive"
                st.markdown(f"""
                <div class="metric-card">
                    <h4>Variance</h4>
                    <p class="{variance_class}">{latest_variance['variance_t']:.3f} t</p>
                    <p class="{variance_class}">{latest_variance['variance_pct']:.1f}%</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                status_color = "🟢" if latest_variance['variance_t'] < 0 else "🔴"
                st.markdown(f"""
                <div class="metric-card">
                    <h4>Status</h4>
                    <p>{status_color} {latest_variance['status']}</p>
                </div>
                """, unsafe_allow_html=True)
            
            # AI-Enhanced Smart Report
            st.markdown('<h2 class="ai-header">🤖 AI-Enhanced Smart Report</h2>', unsafe_allow_html=True)
            
            smart_summary = report_generator.generate_executive_summary(results, variance_data)
            st.markdown(f"""
            <div class="ai-card">
                {smart_summary}
            </div>
            """, unsafe_allow_html=True)
            
            # Budget gauge
            st.subheader("🎯 Budget Performance")
            gauge_fig = create_budget_gauge(
                latest_variance['co2e_t'], 
                latest_variance['carbon_budget_tco2e'],
                f"Carbon Budget - {latest_month}"
            )
            st.plotly_chart(gauge_fig, use_container_width=True)
            
            # Two column layout for charts
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📈 Top Emission Drivers")
                top_drivers = calculator.get_top_drivers(latest_month)
                drivers_fig = create_top_drivers_chart(top_drivers)
                st.plotly_chart(drivers_fig, use_container_width=True)
            
            with col2:
                st.subheader("📋 Variance Analysis")
                variance_table = create_variance_table(variance_data)
                st.dataframe(variance_table, use_container_width=True)
            
            # AI-Enhanced Recommendations
            st.markdown('<h2 class="ai-header">🎯 AI-Enhanced Action Recommendations</h2>', unsafe_allow_html=True)
            
            # Process sustainability documents if uploaded
            industry_docs = []
            if sustainability_docs:
                for doc in sustainability_docs:
                    if doc.type == "text/plain":
                        content = str(doc.read(), "utf-8")
                        industry_docs.append(content)
            
            # Generate enhanced recommendations
            enhanced_recommendations = enhanced_recs.generate_contextual_recommendations(results, industry_docs)
            
            # Display recommendations with AI insights
            for i, rec in enumerate(enhanced_recommendations[:3]):  # Top 3 recommendations
                with st.expander(f"🤖 AI Priority {i+1}: {rec['title']}"):
                    st.write(f"**Description:** {rec['description']}")
                    st.write(f"**Impact Level:** {rec['impact'].title()}")
                    st.write(f"**AI Confidence:** {rec['sentiment']*100:.1f}%")
                    
                    if 'industry_relevance' in rec:
                        st.write(f"**Industry Relevance:** {rec['industry_relevance']*100:.1f}%")
                    
                    # Sentiment analysis
                    sentiment = enhanced_recs.analyze_sentiment(rec['description'])
                    st.write(f"**Sentiment Analysis:**")
                    col_sent1, col_sent2, col_sent3 = st.columns(3)
                    with col_sent1:
                        st.metric("Positive", f"{sentiment['positive']*100:.1f}%")
                    with col_sent2:
                        st.metric("Neutral", f"{sentiment['neutral']*100:.1f}%")
                    with col_sent3:
                        st.metric("Compound", f"{sentiment['compound']:.2f}")
            
            # Document Analysis Section
            if sustainability_docs:
                st.markdown('<h2 class="ai-header">📄 AI Document Analysis</h2>', unsafe_allow_html=True)
                
                # Process documents
                all_docs = []
                for doc in sustainability_docs:
                    if doc.type == "text/plain":
                        content = str(doc.read(), "utf-8")
                        all_docs.append(content)
                
                if all_docs:
                    # Topic Modeling
                    try:
                        topics = doc_analyzer.topic_modeling(all_docs)
                        
                        col_topic1, col_topic2 = st.columns(2)
                        
                        with col_topic1:
                            st.subheader("🧠 Topic Modeling (LDA)")
                            if topics['topics']:
                                for topic in topics['topics']:
                                    st.write(f"**Topic {topic['topic_id']}:** {topic['description']}")
                                    st.write(f"*Keywords:* {', '.join(topic['words'])}")
                                    st.write("---")
                            else:
                                st.write("No topics identified. Try uploading more detailed documents.")
                    except Exception as e:
                        st.warning(f"Topic modeling temporarily unavailable: {str(e)}")
                        st.write("**Fallback Topics:** Energy management, Transportation optimization, Waste reduction")
                    
                    with col_topic2:
                        st.subheader("🏷️ Named Entity Recognition")
                        # Analyze first document for entities
                        entities = doc_analyzer.extract_entities(all_docs[0])
                        
                        for entity_type, entity_list in entities.items():
                            if entity_list:
                                st.write(f"**{entity_type.title()}:**")
                                for entity in entity_list[:5]:  # Show top 5
                                    st.write(f"• {entity}")
                                st.write("---")
                    
                    # Document Search
                    st.subheader("🔍 Document Search")
                    try:
                        doc_search.add_documents(all_docs)
                        
                        search_query = st.text_input("Search sustainability documents:", placeholder="e.g., renewable energy, carbon reduction")
                        if search_query:
                            search_results = doc_search.search(search_query, top_k=3)
                            
                            if search_results:
                                st.write("**Search Results:**")
                                for i, result in enumerate(search_results):
                                    with st.expander(f"Result {i+1} (Similarity: {result['similarity']:.3f})"):
                                        st.write(result['document'][:500] + "..." if len(result['document']) > 500 else result['document'])
                            else:
                                st.write("No relevant documents found.")
                    except Exception as e:
                        st.warning(f"Document search temporarily unavailable: {str(e)}")
                        st.write("**Fallback Search:** Try searching for keywords like 'energy', 'transportation', 'efficiency', or 'renewable'")
            
            # Industry Benchmarking
            st.markdown('<h2 class="ai-header">📊 AI Industry Benchmarking</h2>', unsafe_allow_html=True)
            
            industry_type = st.selectbox("Select Industry Type:", ["manufacturing", "logistics", "office"])
            
            benchmark_results = industry_benchmark.benchmark_performance(results, industry_type)
            
            col_bench1, col_bench2 = st.columns(2)
            
            with col_bench1:
                st.subheader("📈 Performance Comparison")
                st.write(f"**Industry:** {benchmark_results['industry'].title()}")
                st.write(f"**Total Emissions:** {benchmark_results['total_emissions']:.3f} tCO₂e")
                st.write(f"**Benchmark Comparison:** {benchmark_results['benchmark_comparison']}")
                st.write(f"**Improvement Potential:** {benchmark_results['improvement_potential']}")
            
            with col_bench2:
                st.subheader("💡 Industry Best Practices")
                for practice in benchmark_results['recommended_practices']:
                    st.write(f"• {practice}")
            
            # Export section
            st.subheader("📄 Export Reports")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                if st.button("📊 Download Variance Report"):
                    csv = variance_data.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"carbon_variance_report_{latest_month}.csv",
                        mime="text/csv"
                    )
            
            with col2:
                if st.button("📈 Download Detailed Data"):
                    detailed_csv = results['detailed'].to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=detailed_csv,
                        file_name=f"detailed_carbon_data_{latest_month}.csv",
                        mime="text/csv"
                    )
            
            with col3:
                if st.button("🤖 Download AI Report"):
                    ai_report = f"""
                    AI-Enhanced Carbon Budget Report
                    Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
                    
                    {smart_summary}
                    
                    AI Recommendations:
                    {chr(10).join([f"- {rec['title']}: {rec['description']}" for rec in enhanced_recommendations[:3]])}
                    
                    Industry Benchmarking:
                    {benchmark_results['industry'].title()} industry comparison shows {benchmark_results['benchmark_comparison']} performance.
                    """
                    
                    st.download_button(
                        label="Download AI Report",
                        data=ai_report,
                        file_name=f"ai_carbon_report_{latest_month}.txt",
                        mime="text/plain"
                    )
            
        except Exception as e:
            st.error(f"Error processing data: {str(e)}")
            st.write("Please check your CSV file formats and try again.")
    
    else:
        # Show sample data format and AI features
        st.info("👆 Please upload all three CSV files to get started")
        
        st.subheader("📋 Expected CSV Formats")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Activity Data**")
            sample_activity = pd.DataFrame({
                'month': ['2025-10', '2025-10', '2025-10'],
                'site': ['Plant A', 'Plant A', 'Network'],
                'source': ['electricity', 'diesel', 'freight_road'],
                'amount': [12000, 800, 10000],
                'unit': ['kWh', 'liter', 'tonne_km']
            })
            st.dataframe(sample_activity)
        
        with col2:
            st.write("**Emission Factors**")
            sample_ef = pd.DataFrame({
                'source': ['electricity', 'diesel', 'freight_road'],
                'unit': ['kWh', 'liter', 'tonne_km'],
                'ef_kgco2e_per_unit': [0.50, 2.68, 0.062]
            })
            st.dataframe(sample_ef)
        
        with col3:
            st.write("**Budget Data**")
            sample_budget = pd.DataFrame({
                'month': ['2025-10'],
                'site': ['Company'],
                'carbon_budget_tco2e': [8.0]
            })
            st.dataframe(sample_budget)
        
        # AI Features Preview
        st.markdown('<h2 class="ai-header">🤖 AI Features Preview</h2>', unsafe_allow_html=True)
        
        col_ai1, col_ai2 = st.columns(2)
        
        with col_ai1:
            st.markdown("""
            <div class="nlp-feature">
                <h4>🧠 Smart Report Generation</h4>
                <p>Uses TextRank algorithm to auto-generate executive summaries from your carbon data</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="nlp-feature">
                <h4>📄 Document Analysis</h4>
                <p>LDA topic modeling + NER to extract insights from sustainability reports</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="nlp-feature">
                <h4>🔍 Document Search</h4>
                <p>Vector space model + cosine similarity to find relevant sustainability initiatives</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col_ai2:
            st.markdown("""
            <div class="nlp-feature">
                <h4>🎯 Enhanced Recommendations</h4>
                <p>Sentiment analysis + TF-IDF for contextual action suggestions</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="nlp-feature">
                <h4>📊 Industry Benchmarking</h4>
                <p>Compare your performance with industry standards using similarity analysis</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("""
            <div class="nlp-feature">
                <h4>💡 AI Insights</h4>
                <p>Machine learning-powered insights and predictive recommendations</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
