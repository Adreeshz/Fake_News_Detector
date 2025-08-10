import pandas as pd
import os
import re #regular expression
import nltk 
nltk.download('stopwords')
nltk.download('punkt_tab')
nltk.download('wordnet')
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
#natural language toolkit


print("Currrent directory: ", os.getcwd()) #to make sure you are using the correct directory

#loading the dataset

fake_df=pd.read_csv("Fake.csv")
true_df=pd.read_csv("True.csv")

#labelling 

fake_df["label"]=0
true_df["label"]=1

print("fake news dataframe: ")
print(fake_df.head())

print("\ntrue news dataframe: ")
print(true_df.head())

#now combining the two datasets together along with their labels

combine_df=pd.concat([fake_df,true_df], ignore_index=True)

#size of dataset before cleaning
print(f"\nTotal number of dataframes before cleaning the data: {len(combine_df)}")

#removing duplicate and null rows

combine_df.dropna(inplace=True)
combine_df.drop_duplicates(inplace=True)

combine_df.to_csv("Final.csv")

print("\nCombined dataframe after cleaning: ")
print(combine_df.head())

combine_df["full"]=combine_df['title']+' '+combine_df['text']
#this combines the title and text part of the final.csv

combine_df.drop(columns=['title','text'], inplace=True)

print("Combined dataframe after combining title and text: ")
print(combine_df.head())

#lower casing the texts so that all the words are checked equally

combine_df["full"]=combine_df["full"].str.lower()
print("Combined dataframe after all to lower case: ")
print(combine_df.head())

#removing special characters
def removePunctuation(text):
    return re.sub(r'[^\w\s]', '', text) #subsititutes a pattern in a string with another string
                    #r'[^\w\s]' is the regular expression pattern itself hence, it finds every character that is not a word character or a white space

combine_df["full"]=combine_df["full"].apply(removePunctuation) #apply function of pandas library to commit a function to a dataframe
print("Combined dataframe after removing special characters: ")
print(combine_df.head())

#removing the common words to make sure there is no false positives or negatives due to these common words
#e.g. "an", "the", etc.

stop_words= set(stopwords.words('english'))

def removeStopwords(text):
    return ' '.join([word for word in str(text).split() if word not in stop_words])

combine_df["full"]=combine_df["full"].apply(removeStopwords)

print("Combined dataframe after removing stopwords: ")
print(combine_df.head())

#tokenization
combine_df["full"] = combine_df["full"].apply(word_tokenize)
print("Combined dataframe after tokenizing: ")
print(combine_df.head())

#Lemmatization (Backtracking a word to its base form e.g. Better to good

Lemmatizer=WordNetLemmatizer()

def lemmatizeText(tokens):
    return [Lemmatizer.lemmatize(token) for token in tokens]

combine_df['full']=combine_df['full'].apply(lemmatizeText)

#joining the tokens back into a string for TF-IDF vectorizer

combine_df["full"]=combine_df["full"].apply(lambda x: ' '.join(x))

print("Final combined Dataframe: ")
print(combine_df.head())

combine_df.to_csv('Final.csv')
print("Data preprocessing completed.")