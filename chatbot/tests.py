import json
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
            "google.genai.models.Models.generate_content"
        ) as chat:
            embeddings.return_value.embed_documents.side_effect = lambda texts: [[1.0, 0.0]] * len(texts)
            embeddings.return_value.embed_query.return_value = [1.0, 0.0]
            chat.return_value.text = json.dumps({
                "answer": "Sample answer.", "source_ids": [1, 1, 0, 7, True, "2"],
            })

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
            self.assertEqual(len(answer.json()["sources"]), 1)
            self.assertEqual(answer.json()["sources"][0]["document"], "sample_handbook.pdf")
            request = chat.call_args.kwargs
            self.assertEqual(request["model"], "gemini-4-hydrogen")
            self.assertTrue(json.loads(request["contents"])["excerpts"][0]["text"])

    @patch("google.genai.models.Models.generate_content")
    def test_general_question_without_upload(self, generate):
        generate.return_value.text = '{"answer": "Light scatters in the air.", "source_ids": [1]}'
        with tempfile.TemporaryDirectory() as tmp, self.settings(
            GEMINI_API_KEY="test-only", CHROMA_DIR=Path(tmp) / "new-index",
        ):
            response = self.client.post(
                "/ask/", {"question": "Why is the sky blue?"}, content_type="application/json",
            )
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.json()["answer"], "Light scatters in the air.")
        self.assertEqual(response.json()["sources"], [])
        generate.assert_called_once()
        self.assertEqual(generate.call_args.kwargs["model"], "gemini-4-hydrogen")
        self.assertEqual(json.loads(generate.call_args.kwargs["contents"])["excerpts"], [])
