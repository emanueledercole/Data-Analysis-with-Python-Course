from ucimlrepo import fetch_ucirepo
import pandas as pd

# Fetch dataset (UCI dataset ID 20 = Census Income / KDD)
census_income = fetch_ucirepo(id=20)

# Extract features DataFrame
X = census_income.data.features
y = census_income.data.targets

print(X,y)

import pandas as pd

# 1. How many people of each race are represented in this dataset?
print('How many people of each race are represented in this dataset? This should be a Pandas series with race names as the index labels?', end = '')
print(X['race'].value_counts())
print()

# 2. What is the average age of men?
print('Average age of men is: ', end='')
print(X.loc[X['sex'] == 'Male', 'age'].mean())
print()

# 3. What is the percentage of people who have a Bachelor's degree?
print('Percentage of people that hold a bachelors degree: ', end='')
print((X['education'] == 'Bachelors').mean() * 100, '%')
print()

# 4. What percentage of people with advanced education make more than 50K?
# Note: Calculated out of people WITH advanced education
adv_edu_mask = X['education'].isin(['Bachelors', 'Masters', 'Doctorate'])
percentage_adv_high = (y.loc[adv_edu_mask, 'income'] == '>50K').mean() * 100
print('Percentage of people with advanced education earning >50K: ', end='')
print(percentage_adv_high, '%')
print()

# 5. What percentage of people without advanced education make more than 50K?
# Note: Calculated out of people WITHOUT advanced education
non_adv_edu_mask = ~X['education'].isin(['Bachelors', 'Masters', 'Doctorate'])
percentage_non_adv_high = (y.loc[non_adv_edu_mask, 'income'] == '>50K').mean() * 100
print('Percentage of people without advanced education earning >50K: ', end='')
print(percentage_non_adv_high, '%')
print()

# 6. What is the minimum number of hours a person works per week?
min_work_hours = X['hours-per-week'].min()
print('Minimum hours worked per week: ', end='')
print(min_work_hours)
print()

# 7. What percentage of the people who work the minimum number of hours per week have a salary of >50K?
min_workers_mask = X['hours-per-week'] == min_work_hours
percentage_min_hours_high = (y.loc[min_workers_mask, 'income'] == '>50K').mean() * 100
print('Percentage of min-hour workers earning >50K: ', end='')
print(percentage_min_hours_high, '%')
print()

# 8. What country has the highest percentage of people that earn >50K and what is that percentage?
# Combine country with income to calculate proportion per country
df_country_income = pd.concat([X['native-country'], y['income']], axis=1)
country_high_income_pct = (df_country_income.groupby('native-country')['income']
                           .apply(lambda g: (g == '>50K').mean() * 100))

highest_earning_country = country_high_income_pct.idxmax()
highest_earning_country_percentage = country_high_income_pct.max()

print('Highest percentage of people earning >50K by country: ', end='')
print(highest_earning_country, f'({highest_earning_country_percentage:.2f}%)')
print()

# 9. Identify the most popular occupation for those who earn >50K in India.
india_high_income_mask = (X['native-country'] == 'India') & (y['income'] == '>50K')
top_IN_occupation = X.loc[india_high_income_mask, 'occupation'].value_counts().idxmax()

print('Top occupation for >50K earners in India: ', end='')
print(top_IN_occupation)