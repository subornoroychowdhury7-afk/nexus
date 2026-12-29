import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from nexus.memory.vector_store import NexusMemoryStore


class ChromaConnectionTests(unittest.TestCase):
    def test_local_mode_uses_persistent_client(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {}, clear=True):
                with patch("nexus.memory.vector_store.chromadb.PersistentClient") as persistent:
                    client = MagicMock()
                    persistent.return_value = client
                    store = NexusMemoryStore(persist_dir=temp_dir)

            persistent.assert_called_once()
            self.assertEqual(store.storage_mode, "local-persistent")
            self.assertFalse(store.storage_info["durable"])

    def test_remote_private_server_uses_http_client(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "nexus-chroma.internal", "CHROMA_PORT": "8000", "CHROMA_SSL": "false"},
            clear=True,
        ):
            with patch("nexus.memory.vector_store.chromadb.HttpClient") as http_client:
                http_client.return_value = MagicMock()
                store = NexusMemoryStore()

        http_client.assert_called_once()
        kwargs = http_client.call_args.kwargs
        self.assertEqual(kwargs["host"], "nexus-chroma.internal")
        self.assertEqual(kwargs["port"], 8000)
        self.assertFalse(kwargs["ssl"])
        self.assertEqual(store.storage_mode, "remote-server")
        self.assertTrue(store.storage_info["durable"])

    def test_remote_token_is_passed_to_chroma_client_settings(self):
        with patch.dict(
            os.environ,
            {
                "CHROMA_HOST": "https://db.example.test",
                "CHROMA_AUTH_TOKEN": "test-token",
            },
            clear=True,
        ):
            with patch("nexus.memory.vector_store.chromadb.HttpClient") as http_client:
                http_client.return_value = MagicMock()
                NexusMemoryStore()

        settings = http_client.call_args.kwargs["settings"]
        self.assertEqual(
            settings.chroma_client_auth_provider,
            "chromadb.auth.token_authn.TokenAuthClientProvider",
        )
        self.assertEqual(settings.chroma_client_auth_credentials, "test-token")

    def test_require_auth_rejects_missing_token(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "db.example.test", "CHROMA_REQUIRE_AUTH": "true"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "CHROMA_AUTH_TOKEN is missing"):
                NexusMemoryStore()


if __name__ == "__main__":
    unittest.main()
