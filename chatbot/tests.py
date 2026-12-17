import tempfile
from pathlib import Path
from unittest.mock import patch

from django.conf import settings
from django.test import Client, TestCase


class DeploymentTests(TestCase):
    def test_health(self):
        response = self.client.get("/health/")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_pdf_to_answer_behind_https_proxy(self):
        # Use the real PDF parser and local Chroma. No Gemini calls or user data.
        host = "documind-test.onrender.com"
        client = Client(enforce_csrf_checks=True, HTTP_HOST=host, HTTP_X_FORWARDED_PROTO="https")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, self.settings(
            ALLOWED_HOSTS=[host],
            SECURE_PROXY_SSL_HEADER=("HTTP_X_FORWARDED_PROTO", "https"),
            MEDIA_ROOT=Path(tmp) / "media",
            CHROMA_DIR=Path(tmp) / "chroma_db",
            GEMINI_API_KEY="test-only",
        ), patch("chatbot.vector_store.get_embeddings") as embeddings, patch(
            "chatbot.rag_pipeline.ChatGoogleGenerativeAI"
        ) as chat:
            embeddings.return_value.embed_documents.side_effect = lambda texts: [[1.0, 0.0]] * len(texts)
            embeddings.return_value.embed_query.return_value = [1.0, 0.0]
            chat.return_value.invoke.return_value.content = "Sample answer.\nUSED_SOURCES: 1"

            self.assertEqual(client.get("/").status_code, 200)
            headers = {
                "HTTP_ORIGIN": "https://" + host,
                "HTTP_X_CSRFTOKEN": client.cookies["csrftoken"].value,
            }
            with (settings.BASE_DIR / "sample_handbook.pdf").open("rb") as pdf:
                upload = client.post("/upload/", {"document": pdf}, **headers)
            self.assertEqual(upload.status_code, 200, upload.content)
            self.assertGreater(upload.json()["chunks"], 0)
            self.assertTrue((settings.CHROMA_DIR / "chroma.sqlite3").is_file())

            answer = client.post(
                "/ask/",
                {"question": "How much annual leave do employees receive?"},
                content_type="application/json",
                **headers,
            )
            self.assertEqual(answer.status_code, 200, answer.content)
            self.assertEqual(answer.json()["answer"], "Sample answer.")
            self.assertEqual(answer.json()["sources"][0]["document"], "sample_handbook.pdf")
