import pandas as pd

train_df = pd.read_csv('dataset/train_labels.csv')
print('Train label distribution:')
print(train_df['label'].value_counts())
print('\nTest prediction distribution:')
pred_df = pd.read_csv('output/test_predictions.csv')
print(pred_df['prediction'].value_counts())
print('\nSample test predictions:')
print(pred_df.head(15).to_string(index=False))
