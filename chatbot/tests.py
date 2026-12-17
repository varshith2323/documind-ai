import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.conf import settings
from django.test import Client, TestCase, override_settings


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
        generate.return_value.text = "Light scatters in the air."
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


@override_settings(GEMINI_API_KEY="test-only")
class FollowUpTests(TestCase):
    def ask(self, question, session_id=None):
        return self.client.post(
            "/ask/", {"question": question, "session_id": session_id},
            content_type="application/json",
        )

    @patch("chatbot.vector_store.search_documents")
    @patch("google.genai.models.Models.generate_content")
    def test_original_follow_up_skips_pdf_and_uses_only_this_chat(self, generate, search):
        search.return_value = [SimpleNamespace(metadata={}, page_content="PDF contents")]
        generate.return_value.text = '{"answer":"A template renders HTML.","source_ids":[1]}'
        first = self.ask("Explain Django templates.")
        self.assertEqual(first.status_code, 200, first.content)
        generate.return_value.text = "Imagine a restaurant chalkboard."
        second = self.ask("Create an anology of your own, not from the document",
                          first.json()["session_id"])
        self.assertEqual(second.status_code, 200, second.content)
        self.assertEqual(second.json()["answer"], generate.return_value.text)
        self.assertEqual(second.json()["sources"], [])
        search.assert_called_once()
        args = generate.call_args.kwargs
        payload = json.loads(args["contents"])
        self.assertEqual(payload["previous_question"], "Explain Django templates.")
        self.assertEqual(payload["excerpts"], [])
        self.assertEqual(args["config"].response_mime_type, "text/plain")
        self.ask("Explain it without the PDF")
        self.assertNotIn("previous_question", json.loads(generate.call_args.kwargs["contents"]))

    @patch("chatbot.vector_store.search_documents")
    @patch("google.genai.models.Models.generate_content")
    def test_failures_are_distinguishable(self, generate, search):
        search.side_effect = TimeoutError("private detail")
        response = self.ask("Find the template")
        self.assertEqual(response.status_code, 504)
        self.assertIn("Document search", response.json()["error"])
        self.assertNotIn("private detail", response.json()["error"])
        generate.assert_not_called()
        search.side_effect = None
        search.return_value = [SimpleNamespace(metadata={}, page_content="sample")]
        generate.return_value = SimpleNamespace(candidates=[], text='{"answer": "partial')
        response = self.ask("Explain this document")
        self.assertEqual(response.status_code, 502)
        self.assertIn("citation", response.json()["error"])
        generate.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")], text="",
        )
        self.assertIn("limit", self.ask("Explain the file").json()["error"])

    @patch("google.genai.models.Models.embed_content")
    def test_query_timeout_reaches_sdk(self, embed):
        from chatbot.vector_store import get_embeddings

        embed.return_value = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
        self.assertEqual(get_embeddings().embed_query("question"), [1.0, 0.0])
        config = embed.call_args.kwargs["config"]
        self.assertEqual(config.task_type, "RETRIEVAL_QUERY")
        self.assertEqual(config.http_options.timeout, 15000)

    @patch("chatbot.rag_pipeline.time.sleep")
    @patch("google.genai.models.Models.generate_content")
    def test_temporary_gemini_failure_retries_once(self, generate, sleep):
        from google.genai.errors import ServerError
        from chatbot.models import ChatMessage

        unavailable = ServerError(503, {"error": {"message": "busy"}})
        generate.side_effect = [
            unavailable, SimpleNamespace(candidates=[], text="An original analogy.")
        ]
        response = self.ask("Explain templates without the PDF")
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual(response.json()["answer"], "An original analogy.")
        self.assertEqual(generate.call_count, 2)
        sleep.assert_called_once_with(1)
        self.assertEqual(ChatMessage.objects.count(), 2)

        generate.reset_mock()
        generate.side_effect = unavailable
        response = self.ask("Explain it without the document", response.json()["session_id"])
        self.assertEqual(response.status_code, 503)
        self.assertIn("temporarily unavailable", response.json()["error"])
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(ChatMessage.objects.count(), 2)

    @patch("google.genai.models.Models.generate_content")
    def test_quota_failure_is_not_retried(self, generate):
        from google.genai.errors import ClientError

        generate.side_effect = ClientError(429, {"error": {"message": "private detail"}})
        response = self.ask("Explain templates without the PDF")
        self.assertEqual(response.status_code, 429)
        self.assertNotIn("private detail", response.json()["error"])
        generate.assert_called_once()

    @patch("chatbot.vector_store.search_documents")
    @patch("google.genai.models.Models.generate_content")
    def test_create_analogy_recovers_from_timeout(self, generate, search):
        import httpx
        from chatbot.models import ChatMessage

        search.return_value = [SimpleNamespace(metadata={}, page_content="School roster")]
        generate.return_value = SimpleNamespace(
            candidates=[], text='{"answer":"Add a student.","source_ids":[1]}',
        )
        first = self.ask("what is create operation in django")
        session_id = first.json()["session_id"]
        previous = "ok explain the create operation of django with an anology"
        self.assertEqual(self.ask(previous, session_id).status_code, 200)

        generate.reset_mock()
        generate.side_effect = [
            httpx.ReadTimeout("slow response"),
            SimpleNamespace(candidates=[], text="Imagine opening a new library account."),
        ]
        # Simulate the first attempt using its entire 18s, then a 1s backoff.
        with patch("chatbot.rag_pipeline.time") as clock, patch(
            "chatbot.rag_pipeline.REQUEST_TIMEOUT_MS", 40000
        ):
            clock.monotonic.side_effect = [0, 0, 0, 0, 0, 0, 18, 19, 23]
            response = self.ask("use your own analogy not from the document", session_id)
        self.assertEqual(response.status_code, 200, response.content)
        self.assertIn("library", response.json()["answer"])
        self.assertEqual(response.json()["sources"], [])
        self.assertEqual(search.call_count, 2)
        self.assertEqual(ChatMessage.objects.filter(session_id=session_id).count(), 6)
        self.assertEqual(generate.call_count, 2)
        first_call, retry = generate.call_args_list
        self.assertEqual(first_call.kwargs["config"].http_options.timeout, 18000)
        self.assertEqual(retry.kwargs["config"].http_options.timeout, 21000)
        self.assertEqual(first_call.kwargs["contents"], retry.kwargs["contents"])
        self.assertEqual(json.loads(retry.kwargs["contents"]), {
            "question": "use your own analogy not from the document",
            "previous_question": previous,
            "excerpts": [],
        })

    @patch("chatbot.rag_pipeline.time.sleep")
    @patch("google.genai.models.Models.generate_content")
    def test_persistent_generation_timeouts_stop_after_two_attempts(self, generate, sleep):
        from google.genai.errors import ServerError

        generate.side_effect = [ServerError(504, {"error": {"message": "busy"}}), TimeoutError()]
        response = self.ask("Use your own analogy")
        self.assertEqual(response.status_code, 504)
        self.assertIn("Gemini generation timed out", response.json()["error"])
        self.assertEqual(generate.call_count, 2)
        sleep.assert_called_once_with(1)
