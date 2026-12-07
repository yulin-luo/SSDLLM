from tqdm import tqdm

_MODEL = None


def _get_model():
    """Lazily initialize BAAI/bge-large-en-v1.5 only when embeddings are requested."""
    global _MODEL
    if _MODEL is None:
        from FlagEmbedding import FlagModel

        _MODEL = FlagModel("BAAI/bge-large-en-v1.5", use_fp16=True)
    return _MODEL


def get_embedding(text):
    text = text.replace("\n", " ")
    return _get_model().encode(text)


def cosine_similarity(embedding1, embedding2):
    return embedding1 @ embedding2.T


def find_most_similar_indices(list1, list2, return_second=False):
    if not list2:
        raise ValueError("Candidate list `list2` must not be empty.")

    embeddings_list1 = [get_embedding(text) for text in list1]
    embeddings_list2 = [get_embedding(text) for text in list2]

    most_similar_indices_list1 = []
    second_similar_indices_list1 = []

    for embedding1 in tqdm(embeddings_list1):
        all_similar_scores = [
            (cosine_similarity(embedding1, embedding2), i)
            for i, embedding2 in enumerate(embeddings_list2)
        ]
        all_similar_scores.sort(reverse=True, key=lambda x: x[0])

        most_similar_indices_list1.append(all_similar_scores[0][1])
        second_idx = all_similar_scores[1][1] if len(all_similar_scores) > 1 else all_similar_scores[0][1]
        second_similar_indices_list1.append(second_idx)

    return most_similar_indices_list1, second_similar_indices_list1


if __name__ == "__main__":
    sentences_1 = ["mood", "action", "location", "joyful"]
    sentences_2 = ["activity", "environment", "emotion", "interaction"]

    most, second = find_most_similar_indices(sentences_1, sentences_2)
    print(most)
    print(second)

    for topic, most_idx in zip(sentences_1, most):
        print(topic, " - ", sentences_2[most_idx])
