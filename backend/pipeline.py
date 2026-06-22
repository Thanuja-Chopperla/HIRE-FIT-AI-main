class SMOTEPipeline:
    def __init__(self, tfidf, model):
        self.tfidf = tfidf
        self.model = model
    def predict(self, X):
        return self.model.predict(self.tfidf.transform(X))
    def predict_proba(self, X):
        return self.model.predict_proba(self.tfidf.transform(X))