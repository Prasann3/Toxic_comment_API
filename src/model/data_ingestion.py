import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import os
import pickle

Raw_data_path = os.path.join(os.getcwd() , "model" , "Data" , "Raw.csv");

df = pd.read_csv(Raw_data_path)
Train_data_path = os.path.join(os.getcwd() , "model" , "Data" , "TrainData");
Test_data_path = os.path.join(os.getcwd() , "model", "Data" , "TestData");

tokenizer = Tokenizer(num_words = 20000 , oov_token = "<OOV>")
tokenizer.fit_on_texts(df['comment_text'])
sequences = tokenizer.texts_to_sequences(df['comment_text'])
padded_sequences = pad_sequences(sequences , maxlen = 300)

if not os.path.exists(Train_data_path) :
    os.makedirs(Train_data_path)

if not os.path.exists(Test_data_path) :
    os.makedirs(Test_data_path)


X_train ,  X_test , y_train , y_test = train_test_split(padded_sequences , df.iloc[: , 2 : ] , test_size = 0.2);

np.save(os.path.join(Train_data_path, "X_train.npy"), X_train)
np.save(os.path.join(Test_data_path, "X_test.npy"), X_test)
y_train.to_csv(os.path.join(Train_data_path, "y_train.csv"), index=False)
y_test.to_csv(os.path.join(Test_data_path, "y_test.csv"), index=False)

with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

print("Data Ingested");