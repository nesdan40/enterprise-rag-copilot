from sentence_transformers import SentenceTransformer

from app.config import EMBEDDING_MODEL_NAME


model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate_embedding(text):
    embedding = model.encode(text)

    return embedding


# if __name__ == "__main__":

#     sample_text = "What is Retrieval-Augmented Generation?"

#     embedding = generate_embedding(sample_text, is_query=True)

#     print(len(embedding))
#     print(embedding[:10])
