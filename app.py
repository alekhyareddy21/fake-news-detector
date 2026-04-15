import joblib

model = joblib.load('model/model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

print("Fake News Detector")
print("Enter news text (or type 'exit'):\n")

while True:
    text = input("News: ")
    if text.lower() == 'exit':
        break

    vect = vectorizer.transform([text])
    pred = model.predict(vect)[0]

    if pred == 1:
        print("\nResult: Real News\n")
    else:
        print("\nResult: Fake News\n")
