import re
import chromadb
from utils.embedding_model import create_embeddings


def extract_filters(question):
    question = question.lower()
    conditions = []

    if re.search(r"\b(female|women|woman)\b", question):
        conditions.append({"Sex": {"$eq": "female"}})
    elif re.search(r"\b(male|men|man)\b", question):
        conditions.append({"Sex": {"$eq": "male"}})

    if re.search(r"\b(survived|survivors|survivor)\b", question):
        if re.search(r"\b(did not survive|not survived|non-survivors)\b", question):
            conditions.append({"Survived": {"$eq": 0}})
        else:
            conditions.append({"Survived": {"$eq": 1}})

    if re.search(r"\b(first class|1st class)\b", question):
        conditions.append({"Pclass": {"$eq": 1}})
    elif re.search(r"\b(second class|2nd class)\b", question):
        conditions.append({"Pclass": {"$eq": 2}})
    elif re.search(r"\b(third class|3rd class)\b", question):
        conditions.append({"Pclass": {"$eq": 3}})

    if re.search(r"\b(missing age|missing ages|age is missing|unknown age)\b", question):
        conditions.append({"Age_missing": {"$eq": True}})

    if len(conditions) == 1:
        return conditions[0]

    if conditions:
        return {"$and": conditions}

    return None


def search_passenger_records(question, n_results=5):
    client = chromadb.PersistentClient(path="vector_db")
    collection = client.get_collection("dataset_collection_v4_experiment")

    filters = extract_filters(question)

    if filters:
        results = collection.get(
            where=filters,
            limit=n_results,
            include=["documents", "metadatas"],
        )
        return {
            "mode": "metadata_filter",
            "total_matches": len(collection.get(where=filters, include=[])["ids"]),
            "documents": results["documents"],
            "metadatas": results["metadatas"],
        }

    embedding = create_embeddings([question])[0]

    results = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=n_results,
        where={"dataset_id": "titanic_experiment"},
        include=["documents", "metadatas", "distances"],
    )

    return {
        "mode": "semantic_search",
        "documents": results["documents"][0],
        "metadatas": results["metadatas"][0],
        "distances": results["distances"][0],
    }
