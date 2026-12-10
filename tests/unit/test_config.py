from __future__ import annotations

import io
import logging

from app.core._logging import connection_id_var, setup_logging
from app.core.config import Settings


def test_settings_defaults_are_cpu_safe() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.PROJECT_NAME == "EchoShield"
    assert cfg.MODEL_NAME == "base"
    assert cfg.BEAM_SIZE == 2
    assert cfg.DEVICE == "cpu"
    assert cfg.COMPUTE_TYPE == "int8"
    assert cfg.POOL_WORKERS is None
    assert cfg.CPU_THREADS is None
    assert cfg.LOCAL_CACHE_MAX_SIZE == 2048
    assert cfg.API_KEY is None


def test_settings_loads_env_example_and_coerces_blanks() -> None:
    cfg = Settings(_env_file=".env.example")
    assert cfg.MODEL_NAME == "base"
    assert cfg.BEAM_SIZE == 2
    assert cfg.DEVICE == "cpu"
    assert cfg.COMPUTE_TYPE == "int8"
    assert cfg.POOL_WORKERS is None
    assert cfg.CPU_THREADS is None
    assert cfg.WHISPER_LANGUAGE is None
    assert cfg.API_KEY is None
    assert cfg.MAX_INFLIGHT_POOL_TASKS is None
    assert cfg.REDIS_TTL_SECONDS == 3600


def test_settings_ignores_extra_env_vars(tmp_path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DOMAIN=echoshield.duckdns.org\nPOOL_WORKERS=   \nCPU_THREADS=  \n",
        encoding="utf-8",
    )
    cfg = Settings(_env_file=env_file)
    assert cfg.POOL_WORKERS is None
    assert cfg.CPU_THREADS is None


def test_setup_logging_configures_root_and_connection_id() -> None:
    root = setup_logging("DEBUG")
    assert len(root.handlers) == 1

    # Re-calling must not duplicate handlers
    root = setup_logging("INFO")
    assert len(root.handlers) == 1

    stream = io.StringIO()
    root.handlers[0].setStream(stream)

    child = logging.getLogger("services.pipeline")
    token = connection_id_var.set("conn-42")
    try:
        child.info("hello world")
    finally:
        connection_id_var.reset(token)

    output = stream.getvalue()
    assert "PID:" in output
    assert "CID:conn-42" in output
    assert "services.pipeline" in output
    assert "hello world" in output
