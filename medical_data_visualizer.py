import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# 1. Import the data from medical_examination.csv and assign it to the df variable
df = pd.read_csv(r'C:\Users\emand\Downloads\FreeCodeCamp\medical_examination.csv')

# 2. Add an overweight column to the data
# Calculate BMI: weight (kg) / (height (m) ** 2). Height is in cm, so divide by 100.
bmi = df['weight'] / ((df['height'] / 100) ** 2)
df['overweight'] = (bmi > 25).astype(int)

# 3. Normalize data by making 0 always good and 1 always bad.
# If cholesterol or gluc is 1 -> 0; if > 1 -> 1.
df['cholesterol'] = (df['cholesterol'] > 1).astype(int)
df['gluc'] = (df['gluc'] > 1).astype(int)


# 4. Draw the Categorical Plot in the draw_cat_plot function
def draw_cat_plot():
    # 5. Create a DataFrame for the cat plot using pd.melt
    df_cat = pd.melt(
        df,
        id_vars=['cardio'],
        value_vars=['cholesterol', 'gluc', 'smoke', 'alco', 'active', 'overweight']
    )

    # 6. Group and reformat the data in df_cat to split it by cardio and show counts.
    # Renaming the column to 'total' ensures seaborn formats the count correctly.
    df_cat = df_cat.groupby(['cardio', 'variable', 'value']).size().reset_index(name='total')

    # 7. Convert the data into long format and create a chart using sns.catplot()
    g = sns.catplot(
        data=df_cat,
        x='variable',
        y='total',
        hue='value',
        col='cardio',
        kind='bar'
    )

    # 8. Get the figure for the output and store it in the fig variable
    fig = g.fig

    # 9. Do not modify the next two lines
    fig.savefig('catplot.png')
    return fig


# 10. Draw the Heat Map in the draw_heat_map function
def draw_heat_map():
    # 11. Clean the data in the df_heat variable by filtering out incorrect patient segments
    df_heat = df[
        (df['ap_lo'] <= df['ap_hi']) &
        (df['height'] >= df['height'].quantile(0.025)) &
        (df['height'] <= df['height'].quantile(0.975)) &
        (df['weight'] >= df['weight'].quantile(0.025)) &
        (df['weight'] <= df['weight'].quantile(0.975))
    ]

    # 12. Calculate the correlation matrix
    corr = df_heat.corr()

    # 13. Generate a mask for the upper triangle
    mask = np.triu(np.ones_like(corr, dtype=bool))

    # 14. Set up the matplotlib figure
    fig, ax = plt.subplots(figsize=(12, 10))

    # Plot the correlation matrix using sns.heatmap()
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt='.1f',
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.5},
        ax=ax
    )

    # Do not modify the next two lines
    fig.savefig('heatmap.png')
    return fig


import medical_data_visualizer
import matplotlib.pyplot as plt

print("--- Testing Categorical Plot ---")
try:
    fig_cat = medical_data_visualizer.draw_cat_plot()
    print("✓ Categorical plot successfully created and saved as 'catplot.png'.")
except Exception as e:
    print(f"✗ Error drawing categorical plot: {e}")

print("\n--- Testing Heat Map ---")
try:
    fig_heat = medical_data_visualizer.draw_heat_map()
    print("✓ Heat map successfully created and saved as 'heatmap.png'.")
except Exception as e:
    print(f"✗ Error drawing heat map: {e}")

# Display the generated plots on screen (if running in a GUI/IDE environment)
plt.show()