import os
import re

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer


class RAGEngine:

    def __init__(self):
        self.embedder = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )

        self.client = (
            OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            if os.getenv("OPENAI_API_KEY")
            else None
        )

        self.chunks = []
        self.embeddings = None

    def document_count(self):
        return len(
            set(chunk["source"] for chunk in self.chunks)
        )

    def chunk_text(
        self,
        text,
        size=700,
        overlap=120
    ):
        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        chunks = []
        start = 0

        while start < len(text):

            end = min(
                len(text),
                start + size
            )

            chunk = text[start:end]

            if chunk:
                chunks.append(chunk)

            if end == len(text):
                break

            start = end - overlap

        return chunks

    def add_document(
        self,
        source,
        text
    ):

        chunks = self.chunk_text(text)

        vectors = self.embedder.encode(
            chunks,
            normalize_embeddings=True
        )

        for chunk, vector in zip(
            chunks,
            vectors
        ):

            self.chunks.append({
                "source": source,
                "text": chunk,
                "embedding": vector
            })

        self.embeddings = np.vstack(
            [
                chunk["embedding"]
                for chunk in self.chunks
            ]
        )

        return len(chunks)

    def retrieve(
        self,
        question,
        k=4
    ):

        if not self.chunks:
            return []

        query_vector = self.embedder.encode(
            [question],
            normalize_embeddings=True
        )[0]

        scores = (
            self.embeddings @ query_vector
        )

        indexes = np.argsort(scores)[::-1][:k]

        return [
            {
                "source": self.chunks[i]["source"],
                "text": self.chunks[i]["text"],
                "score": float(scores[i])
            }
            for i in indexes
        ]

    def answer(self, question):

        sources = self.retrieve(question)

        if not sources:
            return {
                "answer": (
                    "No documents have been uploaded yet."
                ),
                "sources": []
            }

        context = "\n\n".join(
            f"[Source: {source['source']}]\n"
            f"{source['text']}"
            for source in sources
        )

        if not self.client:

            return {
                "answer": (
                    "OPENAI_API_KEY is not configured.\n\n"
                    "Retrieved context:\n\n"
                    + context
                ),
                "sources": sources
            }

        prompt = f"""
You are an AI research assistant.

Answer the user's question ONLY using
the supplied context.

If the context does not contain enough
information, clearly say so.

Do not invent facts.

Context:
{context}

Question:
{question}
"""

        response = self.client.responses.create(
            model=os.getenv(
                "OPENAI_MODEL",
                "gpt-4.1-mini"
            ),
            input=prompt
        )

        return {
            "answer": response.output_text,
            "sources": sources
        }
