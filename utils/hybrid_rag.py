import re

import chromadb
import pandas as pd

from utils.embedding_model import create_embeddings


COLLECTION_NAME = "dataset_collection_v5"


def _get_collection():
    client = chromadb.PersistentClient(path="vector_db")
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Dataset-isolated row-level hybrid RAG"},
        embedding_function=None,
    )


def index_dataframe(dataframe, dataset_id):
    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        return 0

    collection = _get_collection()
    documents = []
    metadatas = []

    for index, row in dataframe.iterrows():
        fields = []

        for column, value in row.items():
            if pd.isna(value):
                value = "Not provided"
            fields.append(f"{column}: {value}")

        documents.append(
            f"Record {index + 1}\n" + "\n".join(fields)
        )

        metadata = {
            "dataset_id": str(dataset_id),
            "row_number": index + 1,
        }

        # Store supported scalar values for exact filtering.
        for column, value in row.items():
            key = re.sub(r"[^a-zA-Z0-9_]", "_", str(column)).lower()

            if not key or key in metadata:
                continue

            if pd.isna(value):
                continue

            if isinstance(value, (bool, int, float, str)):
                metadata[key] = value.item() if hasattr(value, "item") else value

        # Common normalized fields for Titanic-style datasets.
        columns = {str(col).strip().lower(): col for col in dataframe.columns}

        if "sex" in columns:
            metadata["rag_sex"] = str(row[columns["sex"]]).lower()

        if "survived" in columns:
            metadata["rag_survived"] = int(row[columns["survived"]])

        if "pclass" in columns:
            metadata["rag_pclass"] = int(row[columns["pclass"]])

        if "age" in columns:
            metadata["rag_age_missing"] = bool(pd.isna(row[columns["age"]]))

        metadatas.append(metadata)

    embeddings = create_embeddings(documents)
    ids = [f"{dataset_id}_{i}" for i in range(len(documents))]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    return len(documents)


def _extract_filters(question, dataframe):
    question = question.lower()
    columns = {str(col).strip().lower(): col for col in dataframe.columns}
    conditions = []

    if "sex" in columns:
        if re.search(r"\b(female|women|woman)\b", question):
            conditions.append({"rag_sex": {"$eq": "female"}})
        elif re.search(r"\b(male|men|man)\b", question):
            conditions.append({"rag_sex": {"$eq": "male"}})

    if "survived" in columns and re.search(
       r"\b(survive|survived|survivors|survivor)\b", question
    ):
        if re.search(r"\b(did not survive|not survived|non-survivors)\b", question):
            conditions.append({"rag_survived": {"$eq": 0}})
        else:
            conditions.append({"rag_survived": {"$eq": 1}})

    if "pclass" in columns:
        match = re.search(r"\b(first|second|third)\s+class\b", question)
        if match:
            class_number = {"first": 1, "second": 2, "third": 3}[match.group(1)]
            conditions.append({"rag_pclass": {"$eq": class_number}})

    if "age" in columns and re.search(
        r"\b(missing age|missing ages|age is missing|unknown age)\b", question
    ):
        conditions.append({"rag_age_missing": {"$eq": True}})

    if len(conditions) == 1:
        return conditions[0]

    if conditions:
        return {"$and": conditions}

    return None


def retrieve_dataframe_context(question, dataframe, dataset_id, n_results=5):
    collection = _get_collection()
    filters = _extract_filters(question, dataframe)

    where = {"dataset_id": str(dataset_id)}

    if filters:
        where = {"$and": [where, filters]}

        results = collection.get(
            where=where,
            limit=n_results,
            include=["documents", "metadatas"],
        )

        return {
            "mode": "metadata_filter",
            "total_matches": len(
                collection.get(where=where, include=[])["ids"]
            ),
            "documents": results["documents"],
            "metadatas": results["metadatas"],
        }

    embedding = create_embeddings([question])[0]

    results = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=n_results,
        where={"dataset_id": str(dataset_id)},
        include=["documents", "metadatas", "distances"],
    )

    return {
        "mode": "semantic_search",
        "documents": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }
