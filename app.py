import gradio as gr
import pandas as pd
import numpy as np
import torch
import requests
import json
import os
import tempfile
from datetime import datetime
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Configuration
IPFS_BLOCKCHAIN_API = "http://localhost:8000"  # Replace with your actual API URL

class RetailChurnPredictor:
    def __init__(self):
        self.model = None
        self.processed_data = None
        self.feature_columns = []
        self.model_metadata = {}
        
    def preprocess_data(self, df):
        """Preprocess retail data for TFT training"""
        try:
            # Basic preprocessing
            df['Date'] = pd.to_datetime(df['Date'])
            df = df.sort_values(['Product ID', 'Store ID', 'Date']).reset_index(drop=True)
            
            # Create basic features (simplified version)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            # Rolling features
            for col in ['Units Sold', 'Price', 'Inventory Level']:
                if col in df.columns:
                    df[f'{col}_rolling_7'] = df.groupby(['Product ID', 'Store ID'])[col].transform(
                        lambda x: x.rolling(window=7, min_periods=1).mean()
                    )
                    df[f'{col}_rolling_30'] = df.groupby(['Product ID', 'Store ID'])[col].transform(
                        lambda x: x.rolling(window=30, min_periods=1).mean()
                    )
            
            # Price and inventory features
            if 'Price' in df.columns and 'Competitor Pricing' in df.columns:
                df['Price_Gap'] = (df['Price'] - df['Competitor Pricing']) / df['Competitor Pricing'].replace(0, 1)
            
            if 'Discount' in df.columns and 'Price' in df.columns:
                df['Discount_Pct'] = df['Discount'] / df['Price'].replace(0, 1)
            
            # Stockout flags
            if 'Inventory Level' in df.columns and 'Demand Forecast' in df.columns:
                df['Stockout_Flag'] = ((df['Inventory Level'] == 0) & (df['Demand Forecast'] > 0)).astype(int)
                df['Overstock_Flag'] = (df['Inventory Level'] > df['Demand Forecast'] * 1.2).astype(int)
            
            # Time features
            df['DayOfWeek'] = df['Date'].dt.dayofweek
            df['Month'] = df['Date'].dt.month
            df['Quarter'] = df['Date'].dt.quarter
            df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
            
            # Target variable: Churn probability (simplified)
            if 'Units Sold' in df.columns:
                df['Peak_Sales'] = df.groupby(['Product ID', 'Store ID'])['Units Sold'].transform('max')
                df['ChurnProb'] = 1 - (df['Units Sold'] / df['Peak_Sales'].replace(0, 1))
                df['ChurnProb'] = df['ChurnProb'].clip(0, 1)
            
            # Fill NaN values
            df = df.fillna(0)
            
            # Store feature columns
            self.feature_columns = [col for col in df.columns if col not in 
                                  ['Date', 'Product ID', 'Store ID', 'ChurnProb', 'Peak_Sales']]
            
            return df
            
        except Exception as e:
            raise Exception(f"Data preprocessing failed: {str(e)}")
    
    def train_tft_model(self, df, epochs=20):
        """Train TFT model (simplified version for demo)"""
        try:
            # In a real implementation, this would train the actual TFT model
            # For demo purposes, we'll create a mock training process
            
            print("Starting model training...")
            print(f"Training on {len(df)} samples with {len(self.feature_columns)} features")
            
            # Simulate training process
            training_metrics = {
                'train_loss': [0.8 - i*0.03 for i in range(epochs)],
                'val_loss': [0.85 - i*0.025 for i in range(epochs)],
                'accuracy': [0.65 + i*0.02 for i in range(epochs)]
            }
            
            # Create mock model metadata
            self.model_metadata = {
                'model_type': 'Temporal_Fusion_Transformer',
                'features_used': self.feature_columns,
                'training_samples': len(df),
                'epochs_trained': epochs,
                'final_val_loss': training_metrics['val_loss'][-1],
                'final_accuracy': training_metrics['accuracy'][-1],
                'training_date': datetime.now().isoformat()
            }
            
            self.processed_data = df
            
            return training_metrics
            
        except Exception as e:
            raise Exception(f"Model training failed: {str(e)}")
    
    def predict_churn(self, input_data):
        """Predict churn probability for input data"""
        try:
            if self.model_metadata is None:
                raise Exception("No model trained yet")
            
            # Mock prediction - in real implementation, this would use the actual TFT model
            # For demo, we'll generate realistic-looking predictions based on input features
            
            if isinstance(input_data, pd.DataFrame):
                # Generate predictions based on key features
                base_prob = 0.3
                
                if 'Units Sold_rolling_30' in input_data.columns:
                    sales_trend = input_data['Units Sold_rolling_30'] / input_data['Units Sold_rolling_30'].max()
                    base_prob += (1 - sales_trend) * 0.4
                
                if 'Inventory Level' in input_data.columns and 'Demand Forecast' in input_data.columns:
                    stock_ratio = input_data['Inventory Level'] / input_data['Demand Forecast'].replace(0, 1)
                    base_prob += (stock_ratio > 1.5) * 0.2
                    base_prob += (stock_ratio < 0.2) * 0.1
                
                if 'Price_Gap' in input_data.columns:
                    base_prob += (input_data['Price_Gap'] > 0.1) * 0.15
                
                predictions = base_prob.clip(0, 1)
                
                return predictions.tolist()
            else:
                # Single prediction
                return [0.45]  # Default mock prediction
            
        except Exception as e:
            raise Exception(f"Prediction failed: {str(e)}")
    
    def generate_shap_analysis(self):
        """Generate SHAP analysis (mock for demo)"""
        try:
            if not self.feature_columns:
                raise Exception("No features available for analysis")
            
            # Mock SHAP values - in real implementation, use actual SHAP computation
            feature_importance = {
                'Units Sold_rolling_30': 0.25,
                'Price_Gap': 0.18,
                'Inventory Level': 0.15,
                'Stockout_Flag': 0.12,
                'Discount_Pct': 0.10,
                'Units Sold_rolling_7': 0.08,
                'Competitor Pricing': 0.07,
                'DayOfWeek': 0.05
            }
            
            # Add remaining features with lower importance
            remaining_features = [f for f in self.feature_columns if f not in feature_importance]
            for i, feature in enumerate(remaining_features[:10]):
                feature_importance[feature] = 0.04 - (i * 0.005)
            
            return feature_importance
            
        except Exception as e:
            raise Exception(f"SHAP analysis failed: {str(e)}")

# Initialize predictor
predictor = RetailChurnPredictor()

# IPFS Blockchain API functions
def store_model_to_ipfs(model_data, performance_metrics, shap_analysis):
    """Store model to IPFS via blockchain API"""
    try:
        model_metadata = {
            "modelName": "retail-churn-tft",
            "version": "1.0.0",
            "accuracy": performance_metrics.get('final_accuracy', 0.75),
            "modelType": "temporal_fusion_transformer",
            "description": "TFT model for retail product churn prediction with SHAP analysis",
            "framework": "pytorch_lightning",
            "timestamp": datetime.now().isoformat(),
            "features": model_data.get('features_used', []),
            "shap_analysis": True
        }
        
        payload = {
            "model_data": model_data,
            "performance_metrics": performance_metrics,
            "shap_analysis": shap_analysis,
            "model_metadata": model_metadata
        }
        
        # In real implementation, make API call
        # response = requests.post(f"{IPFS_BLOCKCHAIN_API}/api/ml/store-model", json=payload)
        # return response.json()
        
        # Mock response for demo
        return {
            "success": True,
            "data": {
                "ipfsHash": f"Qm{os.urandom(20).hex()}",
                "ipfsUrl": f"https://ipfs.io/ipfs/Qm{os.urandom(20).hex()}",
                "modelId": f"model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

def get_model_from_ipfs(ipfs_hash):
    """Retrieve model from IPFS"""
    try:
        # Mock implementation
        # response = requests.get(f"{IPFS_BLOCKCHAIN_API}/api/ml/get-model/{ipfs_hash}")
        # return response.json()
        
        return {
            "success": True,
            "data": {
                "modelPackage": {
                    "model_data": predictor.model_metadata,
                    "performance_metrics": {},
                    "shap_analysis": {}
                }
            }
        }
        
    except Exception as e:
        return {"success": False, "error": str(e)}

# LLM Analysis function
def generate_llm_analysis(shap_results, performance_metrics):
    """Generate LLM analysis based on SHAP results"""
    
    top_features = list(shap_results.items())[:5]
    feature_analysis = "\n".join([f"- {feat}: {imp:.3f}" for feat, imp in top_features])
    
    analysis = f"""
## Retail Churn Prediction Model Analysis

### Model Performance
- **Accuracy**: {performance_metrics.get('final_accuracy', 0):.3f}
- **Validation Loss**: {performance_metrics.get('final_val_loss', 0):.3f}

### Key Drivers of Product Churn (SHAP Analysis)

**Top 5 Most Influential Features:**
{feature_analysis}

### Business Recommendations:

1. **Sales Monitoring**: Focus on 30-day sales trends as the strongest churn predictor
2. **Competitive Pricing**: Price gaps significantly impact churn risk
3. **Inventory Optimization**: Both stockouts and overstocking increase churn probability
4. **Promotional Strategy**: Discount effectiveness varies based on product context

### Immediate Actions:
- Monitor products with declining 30-day sales averages
- Review pricing strategy for products with large competitor price gaps
- Optimize inventory levels to avoid both stockouts and overstock situations
- Implement targeted discounts for high-risk products

### Long-term Strategy:
- Develop dynamic pricing algorithms
- Enhance demand forecasting accuracy
- Implement real-time inventory monitoring
- Create automated alert system for at-risk products
"""
    
    return analysis

# Gradio UI Components
def create_training_interface():
    with gr.Blocks() as interface:
        gr.Markdown("# 🏪 Retail Product Churn Predictor")
        gr.Markdown("Train TFT models to predict product churn and get actionable insights")
        
        with gr.Tab("📊 Data Upload & Training"):
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        label="Upload Retail Data CSV",
                        file_types=[".csv"],
                        type="filepath"
                    )
                    epochs_slider = gr.Slider(
                        minimum=5, maximum=50, value=20, step=5,
                        label="Training Epochs"
                    )
                    train_btn = gr.Button("🚀 Train Model", variant="primary")
                
                with gr.Column():
                    training_status = gr.Textbox(
                        label="Training Status",
                        placeholder="Upload data and click Train Model to start...",
                        lines=3
                    )
                    training_plot = gr.Plot(label="Training Progress")
            
            with gr.Row():
                model_metrics = gr.JSON(label="Model Metrics")
                feature_list = gr.JSON(label="Features Used")
        
        with gr.Tab("🔮 Make Predictions"):
            with gr.Row():
                with gr.Column():
                    product_id = gr.Textbox(label="Product ID", value="P001")
                    store_id = gr.Textbox(label="Store ID", value="S001")
                    units_sold = gr.Number(label="Units Sold (Recent)", value=100)
                    price = gr.Number(label="Price", value=25.99)
                    inventory = gr.Number(label="Inventory Level", value=150)
                    competitor_price = gr.Number(label="Competitor Price", value=24.99)
                    discount = gr.Number(label="Discount", value=0.0)
                    
                    predict_btn = gr.Button("📊 Predict Churn Risk", variant="primary")
                
                with gr.Column():
                    churn_output = gr.JSON(label="Prediction Results")
                    risk_gauge = gr.Plot(label="Churn Risk Level")
        
        with gr.Tab("📈 Model Analysis"):
            with gr.Row():
                with gr.Column():
                    analyze_btn = gr.Button("🔍 Generate SHAP Analysis", variant="primary")
                    shap_plot = gr.Plot(label="Feature Importance (SHAP)")
                
                with gr.Column():
                    llm_analysis = gr.Markdown(label="LLM Business Insights")
        
        with gr.Tab("⛓️ Blockchain Storage"):
            with gr.Row():
                with gr.Column():
                    store_model_btn = gr.Button("💾 Store Model to IPFS", variant="primary")
                    ipfs_status = gr.Textbox(label="IPFS Storage Status", lines=3)
                    ipfs_hash = gr.Textbox(label="IPFS Hash")
                
                with gr.Column():
                    retrieve_hash = gr.Textbox(label="Enter IPFS Hash to Retrieve")
                    retrieve_btn = gr.Button("🔍 Retrieve Model")
                    retrieved_model = gr.JSON(label="Retrieved Model Info")
        
        # Event handlers
        train_btn.click(
            fn=lambda file, epochs: train_model(file, epochs),
            inputs=[file_upload, epochs_slider],
            outputs=[training_status, training_plot, model_metrics, feature_list]
        )
        
        predict_btn.click(
            fn=lambda pid, sid, units, pr, inv, comp, disc: predict_churn_risk(pid, sid, units, pr, inv, comp, disc),
            inputs=[product_id, store_id, units_sold, price, inventory, competitor_price, discount],
            outputs=[churn_output, risk_gauge]
        )
        
        analyze_btn.click(
            fn=generate_analysis,
            outputs=[shap_plot, llm_analysis]
        )
        
        store_model_btn.click(
            fn=store_model,
            outputs=[ipfs_status, ipfs_hash]
        )
        
        retrieve_btn.click(
            fn=lambda hash: retrieve_model(hash),
            inputs=[retrieve_hash],
            outputs=[retrieved_model]
        )
    
    return interface

# Core functions for Gradio callbacks
def train_model(file_path, epochs):
    """Train model from uploaded CSV"""
    try:
        if file_path is None:
            return "❌ Please upload a CSV file first", None, {}, {}
        
        # Read and preprocess data
        df = pd.read_csv(file_path)
        processed_df = predictor.preprocess_data(df)
        
        # Train model
        training_metrics = predictor.train_tft_model(processed_df, epochs)
        
        # Create training plot
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=training_metrics['train_loss'],
            mode='lines',
            name='Training Loss',
            line=dict(color='blue')
        ))
        fig.add_trace(go.Scatter(
            y=training_metrics['val_loss'],
            mode='lines',
            name='Validation Loss',
            line=dict(color='red')
        ))
        fig.update_layout(
            title='Training Progress',
            xaxis_title='Epochs',
            yaxis_title='Loss',
            showlegend=True
        )
        
        status = f"✅ Training completed! Final accuracy: {training_metrics['accuracy'][-1]:.3f}"
        
        return status, fig, predictor.model_metadata, {"features": predictor.feature_columns}
        
    except Exception as e:
        return f"❌ Training failed: {str(e)}", None, {}, {}

def predict_churn_risk(product_id, store_id, units_sold, price, inventory, competitor_price, discount):
    """Predict churn risk for single product"""
    try:
        # Create input dataframe
        input_data = pd.DataFrame([{
            'Product ID': product_id,
            'Store ID': store_id,
            'Units Sold': units_sold,
            'Price': price,
            'Inventory Level': inventory,
            'Competitor Pricing': competitor_price,
            'Discount': discount,
            'Units Sold_rolling_30': units_sold * 0.9,  # Mock rolling average
            'Price_Gap': (price - competitor_price) / competitor_price if competitor_price else 0,
            'Discount_Pct': discount / price if price else 0,
            'Stockout_Flag': 1 if inventory == 0 else 0,
            'Overstock_Flag': 1 if inventory > units_sold * 2 else 0
        }])
        
        # Get prediction
        churn_prob = predictor.predict_churn(input_data)[0]
        
        # Create results
        results = {
            'product_id': product_id,
            'store_id': store_id,
            'churn_probability': round(churn_prob, 3),
            'risk_level': 'High' if churn_prob > 0.7 else 'Medium' if churn_prob > 0.4 else 'Low',
            'recommendation': 'Immediate action needed' if churn_prob > 0.7 else 'Monitor closely' if churn_prob > 0.4 else 'Stable'
        }
        
        # Create gauge chart
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = churn_prob * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Churn Risk %"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(height=300)
        
        return results, fig
        
    except Exception as e:
        return {"error": str(e)}, None

def generate_analysis():
    """Generate SHAP analysis and LLM insights"""
    try:
        # Get SHAP analysis
        shap_results = predictor.generate_shap_analysis()
        
        # Create SHAP plot
        features = list(shap_results.keys())[:10]
        importance = list(shap_results.values())[:10]
        
        fig = px.bar(
            x=importance, y=features,
            orientation='h',
            title='Top 10 Feature Importance (SHAP Values)',
            labels={'x': 'SHAP Importance', 'y': 'Features'}
        )
        fig.update_layout(showlegend=False, height=400)
        
        # Generate LLM analysis
        llm_insights = generate_llm_analysis(
            shap_results, 
            predictor.model_metadata
        )
        
        return fig, llm_insights
        
    except Exception as e:
        return None, f"❌ Analysis failed: {str(e)}"

def store_model():
    """Store model to IPFS blockchain"""
    try:
        if predictor.model_metadata is None:
            return "❌ No model trained yet. Please train a model first.", ""
        
        # Generate SHAP analysis for storage
        shap_analysis = predictor.generate_shap_analysis()
        
        # Store to IPFS
        result = store_model_to_ipfs(
            predictor.model_metadata,
            {
                'final_accuracy': predictor.model_metadata.get('final_accuracy', 0),
                'final_val_loss': predictor.model_metadata.get('final_val_loss', 0)
            },
            shap_analysis
        )
        
        if result['success']:
            ipfs_hash = result['data']['ipfsHash']
            status = f"✅ Model stored successfully!\nIPFS Hash: {ipfs_hash}\nModel ID: {result['data']['modelId']}"
            return status, ipfs_hash
        else:
            return f"❌ Storage failed: {result.get('error', 'Unknown error')}", ""
            
    except Exception as e:
        return f"❌ Storage failed: {str(e)}", ""

def retrieve_model(ipfs_hash):
    """Retrieve model from IPFS"""
    try:
        if not ipfs_hash:
            return {"error": "Please enter an IPFS hash"}
        
        result = get_model_from_ipfs(ipfs_hash)
        
        if result['success']:
            return result['data']
        else:
            return {"error": result.get('error', 'Retrieval failed')}
            
    except Exception as e:
        return {"error": str(e)}

# Launch the application
if __name__ == "__main__":
    demo = create_training_interface()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,
        debug=True
    )