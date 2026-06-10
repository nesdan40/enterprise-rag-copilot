from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-small-en-v1.5")


def generate_embedding(text):
    embedding = model.encode(text)

    return embedding


# if __name__ == "__main__":

#     sample_text = "What is Retrieval-Augmented Generation?"

#     embedding = generate_embedding(sample_text, is_query=True)

#     print(len(embedding))
#     print(embedding[:10])