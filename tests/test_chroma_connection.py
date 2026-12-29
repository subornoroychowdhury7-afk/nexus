import os
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import httpx
from chromadb.config import DEFAULT_DATABASE, DEFAULT_TENANT, Settings

from nexus.memory import vector_store as vector_store_module
from nexus.memory.vector_store import (
    NexusMemoryStore,
    _create_remote_client,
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

    def test_remote_private_server_uses_supported_builtin_api(self):
        with patch.dict(
            os.environ,
            {
                "CHROMA_HOST": "nexus-chroma.internal",
                "CHROMA_PORT": "8000",
                "CHROMA_SSL": "false",
            },
            clear=True,
        ):
            with patch("nexus.memory.vector_store._create_remote_client") as create_client:
                create_client.return_value = MagicMock()
                store = NexusMemoryStore()

        create_client.assert_called_once()
        settings = create_client.call_args.args[0]
        self.assertEqual(settings.chroma_api_impl, "chromadb.api.fastapi.FastAPI")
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
            with patch("nexus.memory.vector_store._create_remote_client") as create_client:
                create_client.return_value = MagicMock()
                NexusMemoryStore()

        settings = create_client.call_args.args[0]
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
            with patch("nexus.memory.vector_store._create_remote_client") as create_client:
                create_client.return_value = MagicMock()
                NexusMemoryStore()

        settings = create_client.call_args.args[0]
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

    def test_real_chroma_client_constructs_with_bounded_builtin_fastapi(self):
        seen_paths = []

        def respond(request):
            seen_paths.append(request.url.path)
            path = request.url.path
            if path.endswith("/auth/identity"):
                payload = {"user_id": "nexus-test-user"}
            elif path.endswith(f"/tenants/{DEFAULT_TENANT}"):
                payload = {"name": DEFAULT_TENANT}
            elif path.endswith(
                f"/tenants/{DEFAULT_TENANT}/databases/{DEFAULT_DATABASE}"
            ):
                payload = {
                    "id": "00000000-0000-0000-0000-000000000001",
                    "name": DEFAULT_DATABASE,
                    "tenant": DEFAULT_TENANT,
                }
            elif path.endswith("/heartbeat"):
                payload = {"nanosecond heartbeat": 123}
            else:
                return httpx.Response(404, json={"error": "NotFound", "message": path}, request=request)
            return httpx.Response(200, json=payload, request=request)

        transport = httpx.MockTransport(respond)
        settings = Settings(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            chroma_server_host="chroma.example.test",
            chroma_server_http_port=8000,
            chroma_server_ssl_enabled=False,
        )

        # This invokes the real chromadb Client constructor and real FastAPI
        # API implementation. Only network responses are simulated.
        client = _create_remote_client(
            settings,
            DEFAULT_TENANT,
            DEFAULT_DATABASE,
            timeout_seconds=7.5,
            transport=transport,
        )
        try:
            self.assertEqual(settings.chroma_api_impl, "chromadb.api.fastapi.FastAPI")
            self.assertEqual(client._server._session._timeout, httpx.Timeout(7.5))
            self.assertEqual(client.heartbeat(), 123)
            self.assertTrue(any(path.endswith("/auth/identity") for path in seen_paths))
            self.assertTrue(any(path.endswith("/heartbeat") for path in seen_paths))
        finally:
            client.close()


    def test_concurrent_client_initialization_restores_original_httpx_factory(self):
        original_factory = object()
        first_constructor_started = threading.Event()
        release_first_constructor = threading.Event()
        second_lock_attempted = threading.Event()
        errors = []

        class ModuleProxy:
            def __init__(self):
                self.httpx = original_factory

        class ObservableRLock:
            def __init__(self):
                self._lock = threading.RLock()

            def __enter__(self):
                if threading.current_thread().name == "second-client":
                    second_lock_attempted.set()
                self._lock.acquire()
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self._lock.release()

        def fake_chroma_constructor(*args, **kwargs):
            if threading.current_thread().name == "first-client":
                first_constructor_started.set()
                if not release_first_constructor.wait(timeout=5):
                    raise TimeoutError("Timed out waiting to release first Chroma constructor")
            return object()

        module_proxy = ModuleProxy()
        lock = ObservableRLock()
        settings = Settings(chroma_api_impl="chromadb.api.fastapi.FastAPI")

        def create_client():
            try:
                _create_remote_client(settings, DEFAULT_TENANT, DEFAULT_DATABASE, timeout_seconds=5)
            except Exception as exc:  # surfaced in the main test thread
                errors.append(exc)

        with (
            patch.object(vector_store_module, "_CHROMA_FASTAPI_MODULE", module_proxy),
            patch.object(vector_store_module, "_CHROMA_CLIENT_INIT_LOCK", lock),
            patch.object(vector_store_module, "ChromaClient", side_effect=fake_chroma_constructor),
        ):
            first = threading.Thread(target=create_client, name="first-client")
            second = threading.Thread(target=create_client, name="second-client")
            try:
                first.start()
                self.assertTrue(first_constructor_started.wait(timeout=5))
                second.start()
                self.assertTrue(second_lock_attempted.wait(timeout=5))
            finally:
                release_first_constructor.set()
                for thread in (first, second):
                    if thread.ident is not None:
                        thread.join(timeout=5)

        self.assertFalse(first.is_alive(), "First constructor thread did not finish")
        self.assertFalse(second.is_alive(), "Second constructor thread did not finish")
        self.assertEqual(errors, [])
        self.assertIs(
            module_proxy.httpx,
            original_factory,
            "A concurrent initialization left a stale temporary HTTPX factory installed",
        )


if __name__ == "__main__":
    unittest.main()
