from tkinter import *
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
from tkinter import simpledialog

import numpy as np 
import pandas as pd 
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.utils import resample
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression, Lasso, Ridge

from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler  # Optional, for scaling input features
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import os, joblib



global filename
global classifier
global X, y, X_train, X_test, y_train, y_test ,Predictions
global dataset, df1, df2, sc
global le

def upload():
    global filename
    global dataset, df1
    filename = filedialog.askopenfilename(initialdir = "Datasets")
    text.delete('1.0', END)
    text.insert(END,filename+' Loaded\n\n')
    df1= pd.read_csv(filename)
    text.insert(END,'\n\nMicrostrip Antenna Dataset: \n', str(df1.head()))
    text.insert(END,df1.head())

def preprocess():
    global dataset, df1, df2
    global X, y, X_train, X_test, y_train, y_test, sc
    text.delete('1.0', END)

    # Display basic information about the dataset
    #text.insert(END, '\n\nInformation of the dataset: \n', str(df1.info()))
    print(df1.info())
    text.insert(END, '\n\nDescription of the dataset: \n' + str(df1.describe().T))
    text.insert(END, '\n\nChecking null values in the dataset: \n' + str(df1.isnull().sum()))

    # Fill missing values in 'bandwidth'
    df1['bandwidth'].fillna(df1['bandwidth'].mean(), inplace=True)

    n_samples = 1500  # You can adjust this based on your need

    # Resample the dataset (with replacement)
    df_resampled = resample(df1, 
                            replace=True,    # Sample with replacement
                            n_samples=n_samples,  # Number of samples in the resampled set
                            random_state=42)
    df1 = df_resampled.fillna(0)
    text.insert(END, '\n\nFilled null values in the dataset: \n' + str(df1.isnull().sum()))

    # Prepare target and feature variables
    df_target = df1[['s', 'pr', 'p0']].values
    df_features = df1.drop(columns=['s', 'pr', 'p0'], axis=1).values
    sc = StandardScaler()

    # Splitting training data and testing data
    X_train, X_test, y_train, y_test = train_test_split(df_features, df_target, test_size=0.2, random_state=0)
    text.insert(END, "\n\nTotal Records used for training: " + str(len(X_train)) + "\n")
    text.insert(END, "\n\nTotal Records used for testing: " + str(len(X_test)) + "\n\n")

    # Scaling the features
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    # Visualizations
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df1['s'])
    plt.title('Box Plot of s')
    #plt.show()

    # Remove highly correlated features to avoid multicollinearity
    corr_matrix = df1.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    drop_columns = [column for column in upper_tri.columns if any(upper_tri[column] > 0.9)]
    df1 = df1.drop(columns=drop_columns)

    # Normalize feature columns except target columns
    for index in range(len(df1.columns) - 3):  # Exclude the last three columns (target columns)
        df1.iloc[:, index] = (df1.iloc[:, index] - df1.iloc[:, index].mean()) / df1.iloc[:, index].std()

    # Display histograms
    df1.hist(figsize=(14, 16))
    plt.title('histplot of all columns')
    #plt.show()

    # Distplot of 's'
    plt.figure(figsize=(10, 6))
    sns.histplot(df1['s'], kde=True, bins=10)
    plt.title('Distplot of s column')
    #plt.show()

    # Correlation heatmap
    plt.figure(figsize=(14, 14))
    sns.set(font_scale=1)
    sns.heatmap(df1.corr(), cmap='GnBu_r', annot=True, square=True, linewidths=.5)
    plt.title('Variable Correlation')
    plt.show()


    
mae_list = []
mse_list = []
rmse_list = []
r2_list = []

def calculateMetrics(algorithm, predict, testY):
    global X_train, X_test, y_train, y_test 
    # Regression metrics
    mae = mean_absolute_error(testY, predict)
    mse = mean_squared_error(testY, predict)
    rmse = np.sqrt(mse)
    r2 = r2_score(testY, predict)
    
    mae_list.append(mae)
    mse_list.append(mse)
    rmse_list.append(rmse)
    r2_list.append(r2)
    
    print(f"{algorithm} Mean Absolute Error (MAE): {mae:.2f}")
    print(f"{algorithm} Mean Squared Error (MSE): {mse:.2f}")
    print(f"{algorithm} Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"{algorithm} R-squared (R²): {r2:.2f}")
    
    text.insert(END, "Performance Metrics of " + str(algorithm) + "\n")
    text.insert(END, "Mean Absolute Error (MAE): " + str(mae) + "\n")
    text.insert(END, "Mean Squared Error (MSE): " + str(mse) + "\n")
    text.insert(END, "Root Mean Squared Error (RMSE): " + str(rmse) + "\n")
    text.insert(END, "R-squared (R²): " + str(r2) + "\n\n")
    # Convert to pandas Series for better compatibility with seaborn
    testY_series = pd.Series(testY.ravel())  # Ensure it's a 1-D array
    predict_series = pd.Series(predict.ravel())  # Ensure it's a 1-D array

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=testY_series, y=predict_series, alpha=0.6)
    plt.plot([min(testY_series), max(testY_series)], [min(testY_series), max(testY_series)], 'r--', lw=2)  # Line of equality
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.title(algorithm)
    plt.grid(True)
    plt.show()

def LassoRegressor():
    global lasso, X_train, X_test, y_train, y_test
    global predict

    if os.path.exists('Model/LassoRegressor.pkl'):
        # Load the trained Lasso model from the file
        lasso = joblib.load('Model/LassoRegressor.pkl')
        print("Model loaded successfully.")
        predict = lasso.predict(X_test)
        calculateMetrics("Lasso Regressor", predict, y_test)
    else:
        # Train the Lasso model
        lasso = Lasso(alpha=1.0)  # You can tune the 'alpha' parameter (default is 1.0)
        lasso.fit(X_train, y_train)
        # Save the trained model to a file
        joblib.dump(lasso, 'Model/LassoRegressor.pkl')
        print("Model saved successfully.")
        predict = lasso.predict(X_test)
        calculateMetrics("Lasso Regressor", predict, y_test)
        
def RidgeRegressor():
    global ridge, X_train, X_test, y_train, y_test
    global predict

    if os.path.exists('Model/RidgeRegressor.pkl'):
        # Load the trained Ridge model from the file
        ridge = joblib.load('Model/RidgeRegressor.pkl')
        print("Model loaded successfully.")
        predict = ridge.predict(X_test)
        calculateMetrics("Ridge Regressor", predict, y_test)
    else:
        # Train the Ridge model
        ridge = Ridge(alpha=1.0)  # You can tune the 'alpha' parameter (default is 1.0)
        ridge.fit(X_train, y_train)
        # Save the trained model to a file
        joblib.dump(ridge, 'Model/RidgeRegressor.pkl')
        print("Model saved successfully.")
        predict = ridge.predict(X_test)
        calculateMetrics("Ridge Regressor", predict, y_test)
        
def LinearRegressor():
    global LR, X_train, X_test, y_train, y_test 
    #text.delete('1.0', END)
    global predict
   
    
    if os.path.exists('Model/LinearRegressor.pkl'):
        # Load the trained model from the file
        LR = joblib.load('Model/LinearRegressor.pkl')
        print("Model loaded successfully.")
        predict = LR.predict(X_test)
        calculateMetrics("Linear Regressor", predict, y_test)
    else:
        # Train the model (assuming X_train and y_train are defined)
        LR=LinearRegression()
        LR.fit(X_train, y_train)
        # Save the trained model to a file
        joblib.dump(LR, 'Model/LinearRegressor.pkl')
        print("Model saved successfully.")
        predict = LR.predict(X_test)
        calculateMetrics("Linear Regressor", predict, y_test)

def MLP():
    global mlp,  X_train, X_test, y_train, y_test
    global predict

    # Check if the model exists
    if os.path.exists('Model/MLPRegressor.pkl'):
        # Load the trained model from the file
        mlp = joblib.load('Model/MLPRegressor.pkl')  # Change file extension for Keras model
        print("Model loaded successfully.")
        predict = mlp.predict(X_test)
        calculateMetrics("MLP Regressor", predict, y_test)
    else:
        mlp = MLPRegressor(hidden_layer_sizes=(200, 50), max_iter=1000, random_state=42)
        mlp.fit(X_train, y_train)

        # Save the trained model to a file
        joblib.dump(mlp, 'Model/MLPRegressor.pkl')
        print("Model saved successfully.")

        # Make predictions
        predict = mlp.predict(X_test)
        calculateMetrics("MLP Regressor", predict, y_test)


def predict():
    global sc, mlp
    #text.delete('1.0', END)
    file = filedialog.askopenfilename(initialdir="Datasets")
    test = pd.read_csv(file)
    print(test)
    text.delete('1.0', END)
    text.insert(END, f'{filename} Loaded\n')
    text.insert(END, "\n\nloaded test data: \n" + str(test) + "\n")

    test['bandwidth'].fillna(test['bandwidth'].mean(), inplace=True)

    test1 = sc.transform(test)
    
    predict = mlp.predict(test1)

    test[['predicted s','predicted pr','predicted p0']] = predict
    text.insert(END, "\n\nModel Predicted value in test data: \n" + str(test) + "\n")
    
def graph():
    columns = ["Algorithm Name", "MAE", "MSE", "RMSE", "R² Score"]
    algorithm_names = ["Lasso Regression", "Linear Regressor", "MLP Regressor"]
    
    # Combine metrics into a DataFrame
    values = []
    for i in range(len(algorithm_names)):
        values.append([algorithm_names[i], mae_list[i], mse_list[i], rmse_list[i], r2_list[i]])
    
    temp = pd.DataFrame(values, columns=columns)
    text.delete('1.0', END)
    # Insert the DataFrame in the text console
    text.insert(END, "All Model Performance metrics:\n")
    text.insert(END, str(temp) + "\n")
    
    # Plotting the performance metrics
    metrics = ["MAE", "MSE", "RMSE", "R² Score"]
    index = np.arange(len(algorithm_names))  # Positions of the bars

    # Set up the figure and axes
    fig, ax = plt.subplots(figsize=(10, 6))
    bar_width = 0.2  # Width of the bars
    opacity = 0.8

    # Plotting each metric with an offset
    plt.bar(index, mae_list, bar_width, alpha=opacity, color='b', label='MAE')
    plt.bar(index + bar_width, mse_list, bar_width, alpha=opacity, color='g', label='MSE')
    plt.bar(index + 2 * bar_width, rmse_list, bar_width, alpha=opacity, color='r', label='RMSE')
    plt.bar(index + 3 * bar_width, r2_list, bar_width, alpha=opacity, color='y', label='R² Score')

    # Labeling the chart
    plt.xlabel('Algorithm')
    plt.ylabel('Scores')
    plt.title('Performance Comparison of All Models')
    plt.xticks(index + bar_width, algorithm_names)  # Setting the labels for x-axis (algorithms)
    plt.legend()

    # Display the plot
    plt.tight_layout()
    plt.show()


def close():
  main.destroy()

main = Tk()
main.title("Microstrip Antenna Performance Prediction")
main.geometry("1000x850")  # Adjusted window size for a taller text console and reduced width
main.config(bg='LightSlateGray')  # Background color of the main window

# Title Label
font = ('Helvetica', 15, 'bold')
title = Label(main, text='Deep Learning based Data-Driven Insights into Microstrip Antenna Performance', 
              justify=CENTER)
title.config(bg='DarkSlateGray', fg='white')  
title.config(font=font, height=2, width=100)       
title.pack(pady=10)  # Top padding for spacing

# Text Box with Scrollbar (placed at the top, for displaying results/logs)
text_frame = Frame(main, bg='LightSlateGray')
text_frame.pack(pady=20)  # Padding to give space from the title

# Increased the height of the text box and reduced the width slightly
text = Text(text_frame, height=25, width=125, wrap=WORD, bg='white', fg='black', font=('Courier', 12))
scroll = Scrollbar(text_frame, command=text.yview)
text.configure(yscrollcommand=scroll.set)

text.pack(side=LEFT, fill=BOTH, expand=True)  # Expanding text box to full width of its frame
scroll.pack(side=RIGHT, fill=Y)  # Scrollbar on the right

# Frame for Buttons (organized into rows)
button_frame = Frame(main, bg='LightSlateGray')
button_frame.pack(pady=20)  # Padding from the text box

# Button Font and Style
font1 = ('Helvetica', 12, 'bold')

# Helper function to create buttons in rows
def create_button(text, command, row, col):
    Button(button_frame, text=text, command=command, bg='Teal', fg='white', 
           activebackground='SkyBlue', font=font1, width=25).grid(row=row, column=col, padx=15, pady=15)

# First row of buttons
create_button("Upload Antenna Dataset", upload, 0, 0)
create_button("Data Analysis and Preprocessing", preprocess, 0, 1)
create_button("Lasso Regressor", LassoRegressor, 0, 2)

# Second row of buttons
create_button("Linear Regressor", LinearRegressor, 1, 0)
create_button("MLP Model", MLP, 1, 1)
create_button("Performance Metrics Graph", graph, 1, 2)

# Third row of buttons
create_button("Prediction on Test Data", predict, 2, 0)
create_button("Close Application", close, 2, 1)
#create_button("Ridge Regressor", RidgeRegressor, 2, 2)


# Center-align the button frame by adding extra space
main.mainloop()

