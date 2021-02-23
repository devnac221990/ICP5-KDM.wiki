## 1)	For the ICP perform the following: 
Create 5 separate text files containing text data (blogs, news articles etc) and perform the following Tasks:
a.	Find out the top 10  TF-IDF words for the above input.
b.	Find out the top 10  TF-IDF words for the lemmatized input
c.	Find out the top 10 TF-IDF words for the n-gram based input.

2.	Write a simple spark program to read a dataset and find the W2V similar words (words with higher cosine similarity)  for the Top 10  TF-IDF Words
 
a.	Try without NLP
b.	Try with Lemmatization
c.	Try with NGrams

Compare the results from (a) , (b) and (c) 

# Video Link: https://github.com/devnac221990/ICP5-KDM/tree/main/Video

Answer:
Description:
1) Task 1 is to create 5 text files and perform 3 different tasks on the input docs. 
a. Find out the top 10  TF-IDF words for the above input.
The subtask is to extract top 10 tf-idf words from the input files.
# Code Documentation:
!pip install pyspark
from pyspark import SparkContext
sc = SparkContext(master = 'local')

from pyspark.sql import SparkSession
spark = SparkSession.builder \
          .appName("tfidf ICP") \
          .config("spark.some.config.option", "some-value") \
          .getOrCreate()
Explanation:
1) First we install pyspark
2) For this task we create spark context and spark session. We import the necessary libraries pyspark.sql, sc, sparksession builder.
3) We execute the session   

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/icp%205%20-%20screenshot%201.JPG?raw=true)

4) After we build the session we import pandas to read our files created using pandas dataframe. 
import pandas as pd.
pdf = pd.DataFrame({
        'terms': [
            ['spark', 'spark', 'spark', 'is', 'awesome', 'awesome'],
            ['I', 'love', 'spark', 'very', 'very', 'much'],
            ['everyone', 'should', 'use', 'spark'],
            ['life','is','very','good'],
            ['it', 'is', 'too', 'cold' ]
        ]
    })
df = spark.createDataFrame(pdf)
df.show(truncate=False)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/icp%205%20task%201.12.JPG?raw=true)

5) Here we define the numFeatures paramter which takes an integer, which should be larger than the total number of terms in the corpus. And it should be a power of two so that features are mapped evenly to columns.

Code Documentation:
from pyspark.ml.feature import HashingTF
from pyspark.ml import Pipeline

hashtf = HashingTF(numFeatures=pow(2, 4), inputCol='terms', outputCol='features(numFeatures), [index], [term frequency]')
stages = [hashtf]
pipeline = Pipeline(stages=stages)

pipeline.fit(df).transform(df).show(truncate=False)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/icp%205%20task%201.12.JPG?raw=true)

6)  Below in the code, the parameters minTF=1.0,minDF=1.0minTF=1.0,minDF=1.0 and vocabSize=20vocabSize=20 are set, which is larger than the total number of terms. Therefore, all features (terms) will be kept.

Code:

from pyspark.ml.feature import CountVectorizer
from pyspark.ml import Pipeline

countvectorizer = CountVectorizer(minTF=1.0, minDF=1.0, vocabSize=20, 
                                  inputCol='terms', outputCol='features(vocabSize), [index], [term frequency]')
stages = [countvectorizer]
pipeline = Pipeline(stages=stages)

pipeline.fit(df).transform(df).show(truncate=False)


pipeline.fit(df).transform(df).show(truncate=False)

7) In the next step we use flatmap on the documents so that each row has a single term.
Code: 

from pyspark.sql.types import StringType
df_vocab = df.select('terms').rdd.\
            flatMap(lambda x: x[0]).\
            toDF(schema=StringType()).toDF('terms')
df_vocab.show()

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/icp%205%20task%201.13.JPG?raw=true)

8) To calculate the frequency of terms in the docs and order in ascending order we use the following command. the vocab_freq will count the number of each term and show the result

vocab_freq = df_vocab.rdd.countByValue()
pdf = pd.DataFrame({
        'term': list(vocab_freq.keys()),
        'frequency': list(vocab_freq.values())
    })
pdf
tf = spark.createDataFrame(pdf).orderBy('frequency', ascending=False)
tf.show()

Result:
      term|frequency|
+----------+---------+
|   [spark]|        5|
|      [is]|        3|
|    [very]|        3|
| [awesome]|        2|
|       [I]|        1|
|[everyone]|        1|
|    [love]|        1|
|  [should]|        1|
|     [use]|        1|
|    [good]|        1|
|    [much]|        1|
|    [life]|        1|
|      [it]|        1|
|     [too]|        1|
|    [cold]|        1|
+----------+---------+

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%201.14.JPG?raw=true)


9) Step 9 - we create a spark session to apply the word2vec model on the document by creating a dataframe using spark create dataframe. After applying the word2vec model we print the results showing the vector representation of the text in the document.

Code:

spark3 = SparkSession.builder.appName("Word2Vec Example").getOrCreate()
# Input data: Each row is a bag of words from a sentence or document.
documentDF = spark3.createDataFrame([
    ("spark spark spark is awesome awesome.".split(" "), ),
    ("I love spark very very much.".split(" "), ),
    ("everyone should use spark.".split(" "), ),
    ("life is very good".split(" "), ),
    ("it is too cold.".split(" "), )
], ["text"])
# Learn a mapping from words to Vectors.
word2Vec = Word2Vec(vectorSize=3, minCount=0, inputCol="text", outputCol="result")
model = word2Vec.fit(documentDF)
result = model.transform(documentDF)
for row in result.collect():
    text, vector = row
    #printing the results
    print("Text: [%s] => \nVector: %s\n" % (", ".join(text), str(vector)))

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%201/task%202.11.JPG?raw=true)

10) In the next step we find the cosine similarity of the top 10 tfidf word as shown in the screenshot below.
Top 10 tfidf words from the input data
https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%201/top%2010%20tfidf%20words%20from%20the%20input.JPG?raw=true
The code model.findsynonyms is used to find the 5 words showing cosine similarity with the given word. This is done for all the 10 tfidf words.
Code:

# showing the synonyms and cosine similarity of the word in input data
synonyms = model.findSynonyms("awesome", 5)   # its okay for certain words , real bad for others
synonyms.show(5)
+--------+------------------+
|    word|        similarity|
+--------+------------------+
|     use|0.9864492416381836|
|awesome.|0.9357233643531799|
|    good|0.5822964310646057|
|   much.|0.5262214541435242|
|      it|0.3276222348213196|
+--------+------------------+
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%201/task%202.12.JPG?raw=true)
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%201/task%202.13.JPG?raw=true)
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%201/task%202.14.JPG?raw=true)

11) In this step we create a spark session to extract ngrams from the given input text.First we create a dataframe and then transform the model.

Code:
#creating NGrams with n=2 (two words)
ngram = NGram(n=2, inputCol="words", outputCol="ngrams")
ngramDataFrame = ngram.transform(wordDataFrame)

ngramDataFrame.select("ngrams").show(truncate=False)

+-----------------------------------------------------------------+
|ngrams                                                           |
+-----------------------------------------------------------------+
|[spark spark, spark spark, spark is, is awesome, awesome awesome]|
|[I love, love spark, spark very, very very, very much]           |
|[everyone should, should use, use spark]                         |
|[life is, is very, very good]                                    |
|[it is, is too, too cold]                                        |
+-----------------------------------------------------------------+
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%202.12.JPG?raw=true)


12) After extracting the ngrams we apply tfidf vectorizer to calculate the frequency of words and determine the top 10 tfidf words in the input text based on ngram input.

Code:

import pandas as pd
pdf = pd.DataFrame({
        'terms': [
            ['spark', 'spark', 'spark', 'spark', 'spark', 'is', 'is', 'awesome', 'awesome', 'awesome'],
            ['I', 'love', 'love', 'spark', 'spark', 'very', 'very', 'very', 'very', 'much'],
            ['everyone', 'should', 'should', 'use', 'use', 'spark'],
            ['life', 'is', 'is', 'very', 'very', 'good'],
            ['it', 'is', 'is', 'too', 'too', 'cold']
        ]
    })
df = spark.createDataFrame(pdf)
df.show(truncate=False)

from pyspark.ml.feature import HashingTF
from pyspark.ml import Pipeline

hashtf = HashingTF(numFeatures=pow(2, 4), inputCol='terms', outputCol='features(numFeatures), [index], [term frequency]')
stages = [hashtf]
pipeline = Pipeline(stages=stages)

pipeline.fit(df).transform(df).show(truncate=False)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/Task%202.13.JPG?raw=true)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%202.14.JPG?raw=true)

13) In this part we can see the top 10 tfidf words sorted as per the frequency of their occurence in the document.


Code:

vocab_freq = df_vocab.rdd.countByValue()
pdf = pd.DataFrame({
        'term': list(vocab_freq.keys()),
        'frequency': list(vocab_freq.values())
    })
pdf
tf = spark.createDataFrame(pdf).orderBy('frequency', ascending=False)
tf.show()

https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%202.15.JPG?raw=true


14) As per the ouput we received from ngram proocessing we will apply the tfidf vectorizer to check the frequency of terms in the document and list the top 10 tfidf words in the given ngram document.


![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%202/term%20frequency%20for%20ngram.JPG?raw=true)

15) After receiving the output we apply the word2vec model on the text data by creating a sparksession and byuilding a dataframe for the ngram input.

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%202/word2vec%202.JPG?raw=true)

16) After getting the vectorization result on the ngram input we check the cosine similarity of the top 10 tfidf words.

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%202/cosine%20similarity%203.JPG?raw=true)
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%202/cosine%20similarity%204.JPG?raw=true)
![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%202/cosine%20similarity%205.JPG?raw=true)

17)  In the final section of the ICP I performed lemmatization on the given input textfile and received the lemma output of the provided textual data. 
For lemmatization I have used spacy library. 

Code:
import spacy
import pandas as pd
sentence = ('Life is best, 
students should love coding, 
everyone should be coding, 
programming is the basic education, 
The temperature is below freezing')
doc = nlp(sentence)
" ".join([token.lemma_ for token in doc])

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%203.11.JPG?raw=true)

18) After performing the lemmatization of the input text I will be using tfidf vectorization to count the frequency of terms in the files. First I took the input and created a dataframe from lemmatized input.

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%203.12.JPG?raw=true)

19) In this step the result displaying the total number of terms and the frequency of terms in the document is extracted.

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%201/task%203.14.JPG?raw=true)

20) After receiving the frequency of terms from the lemmatized input  we create a dataframe and apply the word2vec model on the lemmatized input text. 

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%203/word2vec%202.JPG?raw=true)

21) In the final step we apply the findsynonyms model to the top 10 tfidf words from the lemmatized input and find the cosine similarity. 

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%203/cosine%20similarity%203.JPG?raw=true)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%203/cosine%20similarity%204.JPG?raw=true)

![Alt text](https://github.com/devnac221990/ICP5-KDM/blob/main/Screenshots/task%202/part%203/cosine%20similarity%205.JPG?raw=true)

# Comparing the cosine similarity from different inputs using ngram, plain input text file and lemma
When compared the result from ngram and simple text input without any text processing, the cosine similarity increases when applied in the bigram input text.