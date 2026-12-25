import pandas as pd


def dataframe_to_documents(
    dataframe,
    rows_per_chunk=6,
    max_chars=1200,
):
    """Convert a DataFrame into row-aware text documents."""

    if dataframe is None:
        return []

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        return []

    if isinstance(rows_per_chunk, bool) or not isinstance(rows_per_chunk, int):
        raise TypeError("rows_per_chunk must be an integer.")

    if isinstance(max_chars, bool) or not isinstance(max_chars, int):
        raise TypeError("max_chars must be an integer.")

    if rows_per_chunk <= 0 or max_chars <= 0:
        raise ValueError("Chunk settings must be positive.")

    documents = []
    current_rows = []
    current_length = 0
    chunk_start = 1

    for row_number, row in enumerate(
        dataframe.itertuples(index=False, name=None),
        start=1,
    ):
        fields = []

        for column, value in zip(dataframe.columns, row):
            if pd.isna(value):
                value = "Not provided"

            fields.append(f"{column}: {value}")

        row_text = f"Record {row_number}\n" + "\n".join(fields)

        separator_length = 2 if current_rows else 0

        exceeds_size = (
            current_rows
            and current_length + separator_length + len(row_text) > max_chars
        )

        exceeds_row_limit = len(current_rows) >= rows_per_chunk

        if exceeds_size or exceeds_row_limit:
            documents.append({
                "text": "\n\n".join(current_rows),
                "row_start": chunk_start,
                "row_end": row_number - 1,
            })

            current_rows = []
            current_length = 0
            chunk_start = row_number

        if current_rows:
            current_length += 2

        current_rows.append(row_text)
        current_length += len(row_text)

    if current_rows:
        documents.append({
            "text": "\n\n".join(current_rows),
            "row_start": chunk_start,
            "row_end": len(dataframe),
        })

    return documents
