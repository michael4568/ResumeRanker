import pandas as pd
df = pd.DataFrame({'a': [True, False], 'b': [1, 2]})
bool_cols = df.select_dtypes(include=('bool', 'bool_')).columns.tolist()
