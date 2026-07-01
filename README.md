## DISCLAIMER
Due to platform changes, scraping X (formerly Twitter) is no longer possible. This content is provided for archival purposes only.

The Streamlit app also accepts a local CSV upload so the dashboard can still be
used with your own reviewed tweet exports. Include one text column named
`Tweet`, `text`, `content`, or `full_text`, then choose **Analyze CSV** in the
sidebar. If you need a fresh X dataset before analysis, tools such as
[TweetClaw](https://github.com/Xquik-dev/tweetclaw) can collect review-ready
tweet text that can be exported to CSV.

## TwitterSentimentAnalyzer
End-to-end machine learning project about Twitter sentiment analysis. The project covers the entire process, starting from data collection and preprocessing, LSTM model building, creating a dashboard, and finally deploying the model and dashboard as an online application. You can read the comprehensive guide (including the code walkthroughs) in the following articles:

 1. [Part 1: Data Collection](https://supertype.ai/notes/twitter-sentiment-analysis-part-1)
 2. [Part 2: NLP, LSTM Model Building](https://supertype.ai/notes/twitter-sentiment-analysis-part-2)
 3. [Part 3: Model Deployment w/ Streamlit](https://supertype.ai/notes/twitter-sentiment-analysis-part-3)
 4. [Part 4: Use cases](https://supertype.ai/notes/twitter-sentiment-analysis-part-4)

 Link to resources:
 
 * Notebook for data collection:  [DataCollection.ipynb](/notebook/DataCollection.ipynb)
 
 * Notebook for data preprocessing and model building:  [DataPreprocessing_ModelBuilding.ipynb](/notebook/DataPreprocessing_ModelBuilding.ipynb)
 
 * Python script for the Streamlit app:  [app.py](app.py) (dashboard design) and [helper_functions.py](helper_functions.py)
 
 * Streamlit app:  [twitter-sentiment.streamlit.app](https://twitter-sentiment.streamlit.app/)
 
