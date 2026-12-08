import dotenv # access to environment variables for LLM call
import os # access to environment variables
from transformers import pipeline # HuggingFace pipeline for zero-shot classification
from openai import OpenAI

dotenv.load_dotenv()

class Analyzer:

    def __init__(self): 
        self.classifier = pipeline('zero-shot-classification', 'typeform/distilbert-base-uncased-mnli')

        self.messages=[
                {'role': 'system', 
        'content': '''Classify the sentiment of sentence as positive, negative, or neutral.'''},
                {'role': 'user', 
        'content': '''I love this restaurant.'''},
                {'role': 'assistant', 
        'content': '''Sentiment: Positive.'''},
                {'role': 'user', 
        'content': '''The wait time was too long.'''},
                {'role': 'assistant', 
        'content': '''Sentiment: Negative.'''},
                {'role': 'user', 
        'content': '''It was an average experience, Nothing special.'''},
                {'role': 'assistant', 
        'content': '''Sentiment: Neutral.'''}
        ] 

    def sentiment_analysis(self, sentence):
        labels = ['finance', 'health', 'sports']
        response = self.classifier(sentence, candidate_labels=labels)
        return response
         

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("Fitness activity is good for our health.")
    print(sentiment)  # Expected output: "positive"

if __name__ == "__main__":
    main()


# we can use zero-shot classification, using the same model with different query and labels. We do not 
# need to train a model for sentiment analysis, we can use the same model for different tasks.