import faiss
import numpy as np

class EmbeddingIndex:
    def __init__(self, model):
        self.texts = []
        self.index = None
        self.embeddings = None
        self.model = model

    def add_texts(self, texts):
        self.texts.extend(texts)
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        if self.index is None:
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
            self.embeddings = embeddings
        else:
            self.embeddings = np.vstack((self.embeddings, embeddings))
        self.index.add(embeddings)

    def search(self, query, top_k=3):
        query_emb = self.model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, top_k)
        return [self.texts[i] for i in indices[0]]
