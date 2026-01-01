import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm

data = pd.read_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/D600 Task 3 Dataset 1 Housing Information.csv")

# Define independent and dependent variables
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


# Perform PCA
pca = PCA()
pca.fit(standardized_data)

# Get the PCA components
prinicpal_components = pca.components_

# Create a DataFrame for the PCA components
pca_df = pd.DataFrame(
    prinicpal_components, 
    columns=independent_vars,
    index=[f'PC{i+1}' for i in range(len(prinicpal_components))]
)

print("\nFull Principal Component Matrix:")
print(pca_df)

# Get the explained variance and eigenvalues
explained_var = pca.explained_variance_
explained_variance_ratio = pca.explained_variance_ratio_

# Create a DataFrame for explained variance
explained_variance = pd.DataFrame({
    'Principal Component': [f'PC{i+1}' for i in range(len(explained_var))],
    'Eigenvalue': explained_var,
})

print("\nExplained Variance (Eigenvalues):")
print(explained_variance)

# Plot scree plot
plt.figure(figsize=(10, 6))
plt.plot(range(1, len(explained_variance_ratio) + 1), explained_variance_ratio, marker='o', linestyle='--')
plt.title('Scree Plot')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.grid(True)
plt.xticks(range(1, len(explained_variance_ratio) + 1))
plt.savefig("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/scree_plot.png")
plt.show()

# Apply Kaiser Rule
num_components_kaiser = sum(explained_var > 1)
print(f"\nNumber of components according to Kaiser Rule: {num_components_kaiser}")

# Extract retained components
pca_reduced = PCA(n_components=num_components_kaiser)
reduced_components = pca_reduced.fit_transform(standardized_data)

# Create a DataFrame for the reduced components
pc_columns = [f'PC{i+1}' for i in range(num_components_kaiser)]
reduced_df = pd.DataFrame(reduced_components, columns=pc_columns)

# Adding response variable to PCA DataFrame
reduced_df[dependent_var] = cleaned_data[dependent_var].values

# Save full PCA DataFrame to CSV
reduced_df.to_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/pca_with_price.csv", index=False)

# Split into training and testing set into 80/20 ratio
train_data, test_data = train_test_split(reduced_df, test_size=0.2, random_state=42)

# Save training and testing sets to CSV
train_data.to_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/train_data.csv", index=False)
test_data.to_csv("C:/Users/Earl/Desktop/Masters_CourseWork/D600_DataMining/Task3/test_data.csv", index=False)

# Defining X and y
X = train_data.drop(columns=[dependent_var])
y = train_data[dependent_var]
X = sm.add_constant(X)

# Backward stepwise elimination
def backward_elimination(X, y, significance_level=0.05):
    X = X.copy()
    while True:
        model = sm.OLS(y, X).fit()
        max_p_value = model.pvalues.max()
        if max_p_value > significance_level:
            excluded_feature = model.pvalues.idxmax()
            X = X.drop(columns=[excluded_feature])
            print(f"Dropping {excluded_feature} with p-value {max_p_value:.4f}")
        else:
            break
    return sm.OLS(y, X).fit()

# Fit optimal model
final_model = backward_elimination(X, y)

# Print the summary of the final model
print("\nFinal Model Summary:")
print(final_model.summary())

# Predict on training set
train_predictions = final_model.predict(final_model.model.exog)

# Actual values
y_actual = final_model.model.endog

# Calculate MSE
mse_train = mean_squared_error(y, train_predictions)
print(f"\nMean Squared Error on Training Set: {mse_train:.4f}")

# Predict on test set using only the retained components
used_features = [var for var in final_model.model.exog_names if var != 'const']

# Prepare X_test and y_test
X_test = test_data[used_features]
X_test = sm.add_constant(X_test)
y_test = test_data[dependent_var]

# Predict and calculate MSE on test set
test_predictions = final_model.predict(X_test)
mse_test = mean_squared_error(y_test, test_predictions)

print(f"\nMean Squared Error on Test Set: {mse_test:.4f}")

# Q-Q plot for residuals
sm.qqplot(final_model.resid, line='45', fit=True)
plt.title('Q-Q Plot of Residuals')
plt.grid(True)
plt.show()