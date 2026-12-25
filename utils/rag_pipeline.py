from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def split_text(text):
    """
    Split text into overlapping chunks for RAG processing.

    Returns an empty list for None or blank text.
    Raises TypeError for unsupported input types.
    """

    if text is None:
        return []

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )

    return splitter.split_text(text)
