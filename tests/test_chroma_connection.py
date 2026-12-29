import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import httpx

from nexus.memory.vector_store import (
    BoundedFastAPI,
    NexusMemoryStore,
    get_chroma_request_timeout_seconds,
)


class ChromaConnectionTests(unittest.TestCase):
    def test_local_mode_uses_persistent_client(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.dict(os.environ, {"CHROMA_HOST": "", "NEXUS_CHROMA_PATH": ""}):
                with patch("nexus.memory.vector_store.chromadb.PersistentClient") as persistent:
                    persistent.return_value = MagicMock()
                    store = NexusMemoryStore(persist_dir=temp_dir)

            persistent.assert_called_once()
            self.assertEqual(store.storage_mode, "local-persistent")
            self.assertFalse(store.storage_info["durable"])
            self.assertEqual(persistent.call_args.kwargs["path"], temp_dir)

    def test_remote_private_server_uses_bounded_api_client(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "nexus-chroma.internal", "CHROMA_PORT": "8000", "CHROMA_SSL": "false"},
            clear=True,
        ):
            with patch("nexus.memory.vector_store.ChromaClient") as client:
                client.return_value = MagicMock()
                store = NexusMemoryStore()

        client.assert_called_once()
        settings = client.call_args.kwargs["settings"]
        self.assertEqual(settings.chroma_api_impl, "nexus.memory.vector_store.BoundedFastAPI")
        self.assertEqual(settings.chroma_server_host, "nexus-chroma.internal")
        self.assertEqual(settings.chroma_server_http_port, 8000)
        self.assertFalse(settings.chroma_server_ssl_enabled)
        self.assertEqual(store.storage_mode, "remote-server")
        self.assertTrue(store.storage_info["durable"])

    def test_full_url_path_prefix_is_preserved(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "https://db.example.test/chroma", "CHROMA_SSL": "true"},
            clear=True,
        ):
            with patch("nexus.memory.vector_store.ChromaClient") as client:
                client.return_value = MagicMock()
                NexusMemoryStore()

        settings = client.call_args.kwargs["settings"]
        self.assertEqual(settings.chroma_server_host, "https://db.example.test/chroma")
        self.assertTrue(settings.chroma_server_ssl_enabled)

    def test_token_auth_is_configured_only_over_tls(self):
        with patch.dict(
            os.environ,
            {
                "CHROMA_HOST": "https://db.example.test",
                "CHROMA_AUTH_TOKEN": "test-token",
                "CHROMA_SSL": "true",
            },
            clear=True,
        ):
            with patch("nexus.memory.vector_store.ChromaClient") as client:
                client.return_value = MagicMock()
                NexusMemoryStore()

        settings = client.call_args.kwargs["settings"]
        self.assertEqual(
            settings.chroma_client_auth_provider,
            "chromadb.auth.token_authn.TokenAuthClientProvider",
        )
        self.assertEqual(settings.chroma_client_auth_credentials, "test-token")

    def test_token_over_plain_http_is_rejected(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "db.example.test", "CHROMA_AUTH_TOKEN": "test-token"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "requires TLS"):
                NexusMemoryStore()

    def test_require_auth_rejects_missing_token(self):
        with patch.dict(
            os.environ,
            {"CHROMA_HOST": "db.example.test", "CHROMA_REQUIRE_AUTH": "true"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "CHROMA_AUTH_TOKEN is missing"):
                NexusMemoryStore()

    def test_timeout_setting_is_validated(self):
        self.assertEqual(get_chroma_request_timeout_seconds("7.5"), 7.5)
        with self.assertRaisesRegex(ValueError, "between 1 and 120"):
            get_chroma_request_timeout_seconds("0")
        with self.assertRaisesRegex(ValueError, "between 1 and 120"):
            get_chroma_request_timeout_seconds("121")

    def test_bounded_fastapi_replaces_unbounded_transport(self):
        old_session = MagicMock()
        old_session.headers = {"Authorization": "Bearer test"}
        with patch("nexus.memory.vector_store.ChromaFastAPI.__init__", autospec=True) as base_init:
            def initialize(instance, system):
                instance._settings = MagicMock()
                instance._settings.chroma_server_ssl_verify = None
                instance._session = old_session
                instance._http_limits = httpx.Limits()
            base_init.side_effect = initialize

            with patch("nexus.memory.vector_store.httpx.Client") as client_factory:
                new_session = MagicMock()
                new_session.headers = MagicMock()
                client_factory.return_value = new_session
                BoundedFastAPI(MagicMock())

        self.assertEqual(client_factory.call_args.kwargs["timeout"], httpx.Timeout(15.0))
        self.assertEqual(client_factory.call_args.kwargs["limits"], httpx.Limits())
        new_session.headers.update.assert_called_once_with({"Authorization": "Bearer test"})
        old_session.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
