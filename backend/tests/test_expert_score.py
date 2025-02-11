import pandas as pd
import requests

df = pd.read_csv('aimo_score_testing_data.csv')
df_no_target = df.drop('target', axis=1)  # Assuming 'expert_score' is target column
df_no_target.to_csv('aimo_score_testing_data_no_target.csv', index=False)

files = {'file': open('aimo_score_testing_data_no_target.csv', 'rb')}
response = requests.post('http://localhost:5000/weakest-link/predict', files=files)
print(response.json())