import streamlit as st 
import numpy as np 
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load the LSTM Model
model=load_model('LSTM.h5')

#Load Tokenizer
with open('tokenizer.pickle', 'rb') as file:
    tokenizer=pickle.load(file)

def predict(model, tokenizer, sent, max_len):
    token_list = tokenizer.texts_to_sequences([sent])[0]
    if len(token_list)>=max_len:
        token_list=token_list[-(max_len-1):]
    token_list=pad_sequences([token_list], maxlen=max_len-1)
    predicted=model.predict(token_list, verbose=0)
    index=np.argmax(predicted, axis=1)
    for word, i in tokenizer.word_index.items():
        if i==index:
            return word
    return None

max_len = model.input_shape[1]+1
st.title('Predict Next Word')
input_text=st.text_input('Enter the sequence of words')
if st.button('Predict'):
    next_word=predict(model, tokenizer, input_text, max_len)
    st.write(f'Next word: {next_word}')