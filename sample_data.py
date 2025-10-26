import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sample_data():
    """Generate sample retail data for testing"""
    np.random.seed(42)
    
    # Generate dates (last 180 days)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    dates = [start_date + timedelta(days=i) for i in range(181)]
    
    products = [f"P{str(i).zfill(3)}" for i in range(1, 21)]  # 20 products
    stores = [f"S{str(i).zfill(3)}" for i in range(1, 6)]     # 5 stores
    
    data = []
    for date in dates:
        for product in products:
            for store in stores:
                # Base sales with seasonality and trends
                base_sales = np.random.randint(50, 150)
                day_of_week_effect = 0.2 if date.weekday() in [5, 6] else 0  # Weekend boost
                monthly_effect = 0.3 if date.month in [11, 12] else 0  # Holiday boost
                
                units_sold = int(base_sales * (1 + day_of_week_effect + monthly_effect) + np.random.normal(0, 10))
                units_sold = max(10, units_sold)  # Minimum sales
                
                price = round(np.random.uniform(10, 200), 2)
                inventory_level = np.random.randint(50, 500)
                
                data.append({
                    'product_id': product,
                    'store_id': store,
                    'date': date.strftime('%Y-%m-%d'),
                    'units_sold': units_sold,
                    'price': price,
                    'inventory_level': inventory_level
                })
    
    df = pd.DataFrame(data)
    df.to_csv('sample_retail_data.csv', index=False)
    print(f"✅ Generated sample data: {len(df)} rows")
    return df

if __name__ == "__main__":
    generate_sample_data()