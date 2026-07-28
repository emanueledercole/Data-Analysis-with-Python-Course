import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress

def draw_plot():
    # 1. Read data from file
    df = pd.read_csv('epa-sea-level.csv')

    # 2. Create scatter plot
    plt.figure(figsize=(12, 6))
    plt.scatter(df['Year'], df['CSIRO Adjusted Sea Level'], color='blue', s=15, alpha=0.7)

    # 3. Create first line of best fit (all available data -> predicted to 2050)
    res_all = linregress(df['Year'], df['CSIRO Adjusted Sea Level'])
    
    # Generate x values from 1880 through 2050
    x_pred1 = pd.Series([i for i in range(1880, 2051)])
    y_pred1 = res_all.slope * x_pred1 + res_all.intercept
    
    plt.plot(x_pred1, y_pred1, color='red', linewidth=2, label='Fit: All Data (1880-2050)')

    # 4. Create second line of best fit (data from year 2000 onwards -> predicted to 2050)
    df_recent = df[df['Year'] >= 2000]
    res_recent = linregress(df_recent['Year'], df_recent['CSIRO Adjusted Sea Level'])
    
    # Generate x values from 2000 through 2050
    x_pred2 = pd.Series([i for i in range(2000, 2051)])
    y_pred2 = res_recent.slope * x_pred2 + res_recent.intercept
    
    plt.plot(x_pred2, y_pred2, color='green', linewidth=2, label='Fit: 2000 Onwards (2000-2050)')

    # 5. Add labels, title, and styling
    plt.xlabel('Year')
    plt.ylabel('Sea Level (inches)')
    plt.title('Rise in Sea Level')
    plt.xlim(1875, 2055)
    
    # Save plot and return data for testing
    plt.savefig('sea_level_plot.png')
    return plt.gca()