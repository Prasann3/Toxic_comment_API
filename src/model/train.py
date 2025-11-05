import pandas as pd
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, GRU, Dense, Dropout, Bidirectional, BatchNormalization
from sklearn.model_selection import train_test_split
import pickle
import os
Raw_data_path = os.path.join(os.getcwd() , "model" , "Data" , "Raw.csv");
TOKENIZER_PATH = os.path.join(os.getcwd(), "model", "tokenizer.pkl")
Train_data_path = os.path.join(os.getcwd() , "model" , "Data" , "TrainData");
Test_data_path = os.path.join(os.getcwd() , "model", "Data" , "TestData");

df = pd.read_csv(Raw_data_path);

with open(TOKENIZER_PATH, "rb") as f:
    tokenizer = pickle.load(f)



model = Sequential([
      Embedding(input_dim = 20000 , output_dim = 128 , input_length = 300) ,
      Bidirectional(LSTM (64 , return_sequences = True)),
      Bidirectional(LSTM(32)),
      Dropout(0.5),
      Dense(6 , activation = 'sigmoid')
])

model.compile(loss = 'binary_crossentropy' , optimizer = 'adam' , metrics = ['accuracy'])
model.build(input_shape = (None , 300))

X_test = np.load(os.path.join(Test_data_path , 'X_test.npy'))
X_train = np.load(os.path.join(Train_data_path , 'X_train.npy'))
y_train = pd.read_csv(os.path.join(Train_data_path , 'y_train.csv'))
y_test = pd.read_csv(os.path.join(Test_data_path , 'y_test.csv'))

history = model.fit(X_train , y_train ,epochs = 5 , validation_data = (X_test , X_test) , batch_size = 32)

loss, accuracy = model.evaluate(X_test , X_test)
print(f"Test Accuracy: {accuracy:.4f}")

model.save('toxic_model.h5')

with open('tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)