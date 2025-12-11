import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from datetime import datetime, timedelta

def generate_data(num_rows):
    customer_ids = [f'CUST_{i}' for i in range(1, 1001)]
    categories = ['Electronics', 'Clothing', 'Home', 'Beauty', 'Sports']
    data = {
        'OrderID': range(1, num_rows + 1),
        'CustomerID': [random.choice(customer_ids) for _ in range(num_rows)],
        'Category': [random.choice(categories) for _ in range(num_rows)],
        'Price': [round(random.uniform(10, 500), 2) for _ in range(num_rows)],
        'Quantity': [random.randint(1, 5) for _ in range(num_rows)],
        'Date': [datetime(2023, 1, 1) + timedelta(days=random.randint(0, 365)) for _ in range(num_rows)]
    }
    return pd.DataFrame(data)

def clean_data(df):
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df['TotalSales'] = df['Price'] * df['Quantity']
    return df

def analyze_sales(df):
    print("--- General Statistics ---")
    print(df.describe())
    print("\n--- Total Sales by Category ---")
    print(df.groupby('Category')['TotalSales'].sum())

def rfm_analysis(df):
    latest_date = df['Date'].max() + timedelta(days=1)
    rfm = df.groupby('CustomerID').agg({
        'Date': lambda x: (latest_date - x.max()).days,
        'OrderID': 'count',
        'TotalSales': 'sum'
    }).reset_index()
    
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    
    rfm['R_Score'] = pd.qcut(rfm['Recency'], 4, labels=[4, 3, 2, 1])
    rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4])
    rfm['M_Score'] = pd.qcut(rfm['Monetary'], 4, labels=[1, 2, 3, 4])
    
    rfm['RFM_Score'] = rfm['R_Score'].astype(str) + rfm['F_Score'].astype(str) + rfm['M_Score'].astype(str)
    
    def segment_customer(score):
        if score == '444':
            return 'Best Customers'
        elif score[1] == '4':
            return 'Loyal Customers'
        elif score[2] == '4':
            return 'Big Spenders'
        elif score[0] == '4':
            return 'Almost Lost'
        else:
            return 'Standard Customers'
            
    rfm['Segment'] = rfm['RFM_Score'].apply(segment_customer)
    return rfm

def visualize_results(df, rfm):
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df.groupby(df['Date'].dt.to_period('M'))['TotalSales'].sum().reset_index().astype({'Date': str}), x='Date', y='TotalSales')
    plt.title('Monthly Sales Trend')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('sales_trend.png')
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.countplot(y='Segment', data=rfm, order=rfm['Segment'].value_counts().index)
    plt.title('Customer Segmentation Distribution')
    plt.tight_layout()
    plt.savefig('customer_segments.png')
    plt.show()

if __name__ == "__main__":
    print("Generating Dataset...")
    df = generate_data(50000)
    
    print("Cleaning Data...")
    df = clean_data(df)
    
    print("Analyzing Sales...")
    analyze_sales(df)
    
    print("Performing RFM Analysis...")
    rfm_results = rfm_analysis(df)
    print(rfm_results.head())
    
    print("Visualizing Data...")
    visualize_results(df, rfm_results)
    
    print("Process Complete. Check folder for charts.")
    