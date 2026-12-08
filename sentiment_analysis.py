import argparse

from transformers import pipeline


class Analyzer:
    def __init__(self) -> None:
        self.classifier = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        )

    def sentiment_analysis(self, sentence: str) -> tuple[str, float]:
        result = self.classifier(sentence)[0]
        return result["label"].lower(), result["score"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify a sentence as positive, negative, or neutral."
    )
    parser.add_argument("text", help="The text whose sentiment you want to classify.")
    args = parser.parse_args()

    analyzer = Analyzer()
    sentiment, confidence = analyzer.sentiment_analysis(args.text)
    print(f"Sentiment: {sentiment.capitalize()} (confidence: {confidence:.1%})")


if __name__ == "__main__":
    main()
