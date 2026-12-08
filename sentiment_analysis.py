import dotenv # access to environment variables for LLM call
import os # access to environment variables

from openai import OpenAI

dotenv.load_dotenv()

class Analyzer:

    def __init__(self): 
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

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
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            temperature=0.1, 
            messages=[
                *self.messages,
                {'role': 'user', 'content': sentence}
            ],
        )
        return response.choices[0].message.content
         

def main():
    analyzer = Analyzer()
    sentiment = analyzer.sentiment_analysis("Long waiting time but it was worth it.")
    print(sentiment)  # Expected output: "positive"

if __name__ == "__main__":
    main()