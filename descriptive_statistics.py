import pandas as pd
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/D600 Task 3 Dataset 1 Housing Information.csv")

independent_vars = [
    'SquareFootage', 'EmploymentRate', 'BackyardSpace', 'AgeOfHome',
    'CrimeRate', 'SchoolRating', 'DistanceToCityCenter', 'RenovationQuality',
    'LocalAmenities', 'TransportAccess'
]

dependent_var = 'Price'

# Dropping rows with missing values
cleaned_data = data[independent_vars + [dependent_var]].dropna()

# Standardizing the independent variables
scaler = StandardScaler()
standardized_data = scaler.fit_transform(cleaned_data[independent_vars])

# Creating a DataFrame with standardized data
standardized_df_indep = pd.DataFrame(standardized_data, columns=independent_vars)

# Save Dataseet to CSV
standardized_df_indep.to_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/standardized_data.csv", index=False)

# Descriptive statistics
descriptive_stats = cleaned_data.describe().T
descriptive_stats['Mode'] = cleaned_data.mode().iloc[0]
descriptive_stats['Range'] = descriptive_stats['max'] - descriptive_stats['min']
descriptive_stats['Count'] = cleaned_data.count()

# Save descriptive statistics to CSV
descriptive_stats.to_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/descriptive_stats.csv")

# Print the descriptive statistics
print("Descriptive Statistics:")
print(descriptive_stats)