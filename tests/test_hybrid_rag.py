import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd


# Prevent the actual SentenceTransformer model from loading.
fake_embedding_module = types.ModuleType("utils.embedding_model")
fake_embedding_module.create_embeddings = MagicMock()

with patch.dict(sys.modules, {"utils.embedding_model": fake_embedding_module}):
    from utils import hybrid_rag


class TestHybridRAG(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "Sex": ["female", "male", "female"],
            "Survived": [1, 0, 1],
            "Pclass": [1, 3, 2],
            "Age": [25, None, 30],
        })

        self.collection = MagicMock()

    def test_index_dataframe(self):
        with patch.object(hybrid_rag, "_get_collection", return_value=self.collection), \
             patch.object(
                 hybrid_rag,
                 "create_embeddings",
                 return_value=np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
             ):
            result = hybrid_rag.index_dataframe(self.df, "dataset_1")

        self.assertEqual(result, 3)
        self.collection.upsert.assert_called_once()

    def test_index_empty_dataframe(self):
        result = hybrid_rag.index_dataframe(pd.DataFrame(), "dataset_1")

        self.assertEqual(result, 0)
        self.collection.upsert.assert_not_called()

    def test_index_invalid_input(self):
        with self.assertRaises(TypeError):
            hybrid_rag.index_dataframe(["invalid"], "dataset_1")

    def test_extract_female_filter(self):
        result = hybrid_rag._extract_filters("show female passengers", self.df)

        self.assertEqual(result, {"rag_sex": {"$eq": "female"}})

    def test_extract_survivor_filter(self):
        result = hybrid_rag._extract_filters("show passengers who survived", self.df)

        self.assertEqual(result, {"rag_survived": {"$eq": 1}})

    def test_extract_non_survivor_filter(self):
        result = hybrid_rag._extract_filters("show passengers who did not survive", self.df)

        self.assertEqual(result, {"rag_survived": {"$eq": 0}})

    def test_extract_class_filter(self):
        result = hybrid_rag._extract_filters("show third class passengers", self.df)

        self.assertEqual(result, {"rag_pclass": {"$eq": 3}})

    def test_extract_missing_age_filter(self):
        result = hybrid_rag._extract_filters("show passengers with missing age", self.df)

        self.assertEqual(result, {"rag_age_missing": {"$eq": True}})

    def test_extract_combined_filters(self):
        result = hybrid_rag._extract_filters(
            "show female passengers who survived", self.df
        )

        self.assertEqual(
            result,
            {
                "$and": [
                    {"rag_sex": {"$eq": "female"}},
                    {"rag_survived": {"$eq": 1}},
                ]
            },
        )

    def test_extract_no_filters(self):
        result = hybrid_rag._extract_filters("show passenger information", self.df)

        self.assertIsNone(result)

    def test_semantic_retrieval(self):
        self.collection.query.return_value = {
            "documents": [["Record 1"]],
            "metadatas": [[{"dataset_id": "dataset_1"}]],
            "distances": [[0.25]],
        }

        with patch.object(hybrid_rag, "_get_collection", return_value=self.collection), \
             patch.object(
                 hybrid_rag,
                 "create_embeddings",
                 return_value=np.array([[0.1, 0.2]])
             ):
            result = hybrid_rag.retrieve_dataframe_context(
                "show passenger information", self.df, "dataset_1"
            )

        self.assertEqual(result["mode"], "semantic_search")
        self.assertEqual(result["documents"], ["Record 1"])
        self.assertEqual(result["distances"], [0.25])

    def test_metadata_filter_retrieval(self):
        self.collection.get.side_effect = [
            {
                "documents": ["Record 1"],
                "metadatas": [{"dataset_id": "dataset_1"}],
            },
            {"ids": ["dataset_1_0"]},
        ]

        with patch.object(hybrid_rag, "_get_collection", return_value=self.collection):
            result = hybrid_rag.retrieve_dataframe_context(
                "show female passengers", self.df, "dataset_1"
            )

        self.assertEqual(result["mode"], "metadata_filter")
        self.assertEqual(result["total_matches"], 1)
        self.assertEqual(result["documents"], ["Record 1"])


if __name__ == "__main__":
    unittest.main()
