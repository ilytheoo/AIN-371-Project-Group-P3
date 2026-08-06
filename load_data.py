import pandas as pd 
from database import engine 

df = pd.read_csv('synthetic_students.csv')

print(df.columns)
df.to_sql("training_data", engine, if_exists="append", index=False)