"""Modal deployment entry point for the GPU-backed FastAPI application."""

from pathlib import Path

import modal

APP_NAME = "qwen-multi-reasoning"
LOCAL_ROOT = Path(__file__).resolve().parent
LOCAL_ADAPTER_DIR = LOCAL_ROOT / "qwen2.5-rl-reasoning-adapter"

REMOTE_APP_DIR = "/app"
REMOTE_ADAPTER_DIR = f"{REMOTE_APP_DIR}/qwen2.5-rl-reasoning-adapter"
CACHE_DIR = "/cache"

BASE_MODEL_NAME = "Qwen/Qwen2.5-Math-7B-Instruct"
JUDGE_MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
CODE_MODEL_NAME = "Qwen/Qwen2.5-Coder-7B-Instruct"

BACKEND_DEPENDENCIES = (
    "torch>=2.7,<3",
    "transformers==4.57.1",
    "peft==0.20.0",
    "accelerate>=1.2,<2",
    "bitsandbytes>=0.45,<1",
    "safetensors>=0.4.5,<1",
    "huggingface-hub>=0.28,<2",
    "fastapi>=0.115,<1",
    "pydantic>=2.9,<3",
    "uvicorn[standard]>=0.30,<1",
)

backend_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(*BACKEND_DEPENDENCIES)
    .env(
        {
            "HF_HOME": CACHE_DIR,
            "MODEL_DIR": REMOTE_ADAPTER_DIR,
            "JUDGE_MODEL_NAME": JUDGE_MODEL_NAME,
            "CODE_MODEL_NAME": CODE_MODEL_NAME,
            "POLICY_LOAD_IN_4BIT": "false",
            "ALLOW_VERBOSE_LOGGING": "false",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

gpu_image = (
    backend_base_image.add_local_file(
        str(LOCAL_ROOT / "backend_api.py"),
        f"{REMOTE_APP_DIR}/backend_api.py",
        copy=True,
    )
    .add_local_file(
        str(LOCAL_ROOT / "api_security.py"),
        f"{REMOTE_APP_DIR}/api_security.py",
        copy=True,
    )
    .add_local_dir(
        str(LOCAL_ADAPTER_DIR),
        REMOTE_ADAPTER_DIR,
        copy=True,
        # The application loads the root adapter. The different ref checkpoint is
        # retained locally for provenance but is not needed for inference.
        ignore=["ref/**"],
    )
)

proxy_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "fastapi>=0.115,<1",
        "pydantic>=2.9,<3",
        "uvicorn[standard]>=0.30,<1",
    )
    .add_local_file(
        str(LOCAL_ROOT / "api_security.py"),
        f"{REMOTE_APP_DIR}/api_security.py",
        copy=True,
    )
)

model_cache = modal.Volume.from_name(
    "qwen-multi-reasoning-model-cache",
    create_if_missing=True,
)
api_secret = modal.Secret.from_name("qwen-api-auth")

app = modal.App(APP_NAME)


@app.function(
    image=backend_base_image,
    volumes={CACHE_DIR: model_cache},
    timeout=3600,
)
def download_models() -> dict[str, str]:
    """Download public base models once into the persistent Modal volume."""
    from huggingface_hub import snapshot_download

    hub_cache = f"{CACHE_DIR}/hub"
    snapshot_download(BASE_MODEL_NAME, cache_dir=hub_cache)
    snapshot_download(JUDGE_MODEL_NAME, cache_dir=hub_cache)
    snapshot_download(CODE_MODEL_NAME, cache_dir=hub_cache)
    model_cache.commit()

    return {
        "base_model": BASE_MODEL_NAME,
        "judge_model": JUDGE_MODEL_NAME,
        "code_model": CODE_MODEL_NAME,
        "cache": hub_cache,
    }


def check_bill() -> None:
    """Ask budget_guard.py to check the Modal bill, without delaying the answer."""
    try:
        modal.Function.from_name("budget-guard", "check").spawn()
    except Exception as error:
        print(f"Could not start the bill check: {error!r}")


@app.cls(
    image=gpu_image,
    gpu="L4",
    volumes={CACHE_DIR: model_cache},
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=600,
    startup_timeout=600,
)
class ModelWorker:
    """Keep the models resident in one GPU container between authorized calls."""

    @modal.enter()
    def load(self) -> None:
        import importlib
        import sys

        sys.path.insert(0, REMOTE_APP_DIR)
        self.backend = importlib.import_module("backend_api")
        self.backend.load_models()

    @modal.method()
    def health(self) -> dict:
        return self.backend.health()

    @modal.method()
    def generate(self, query: str, n_perspectives: int) -> str:
        try:
            with self.backend.generation_lock:
                return self.backend.generate_answer(
                    query=query,
                    n_perspectives=n_perspectives,
                    verbose=False,
                )
        finally:
            check_bill()


@app.function(
    image=proxy_image,
    secrets=[api_secret],
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=1900,
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def fastapi_app():
    """Authenticate on CPU before allowing a request to start the GPU worker."""
    import logging
    import os
    import sys
    from typing import Annotated

    sys.path.insert(0, REMOTE_APP_DIR)

    from fastapi import Depends, FastAPI, HTTPException
    from fastapi.responses import PlainTextResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
    from pydantic import BaseModel, Field, field_validator

    from api_security import bearer_token_is_valid

    logger = logging.getLogger("qwen_modal_proxy")
    configured_token = os.getenv("API_TOKEN", "").strip()
    if not configured_token:
        raise RuntimeError(
            "The qwen-api-auth Modal secret must contain a non-empty API_TOKEN."
        )

    bearer_scheme = HTTPBearer(auto_error=False)

    def require_api_token(
        credentials: Annotated[
            HTTPAuthorizationCredentials | None,
            Depends(bearer_scheme),
        ],
    ) -> None:
        authorization_header = None
        if credentials is not None:
            authorization_header = f"{credentials.scheme} {credentials.credentials}"

        if not bearer_token_is_valid(configured_token, authorization_header):
            raise HTTPException(
                status_code=401,
                detail="Invalid or missing API bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    class ReasoningRequest(BaseModel):
        query: str = Field(min_length=1, max_length=20_000)
        n_perspectives: int = Field(default=3, ge=0, le=3)

        @field_validator("query")
        @classmethod
        def query_must_contain_text(cls, value: str) -> str:
            value = value.strip()
            if not value:
                raise ValueError("query must contain non-whitespace text")
            return value

    worker = ModelWorker()
    web_app = FastAPI(
        title="Qwen Multi-Reasoning API",
        version="1.1.0",
    )

    @web_app.get(
        "/health",
        dependencies=[Depends(require_api_token)],
    )

    def health() -> dict:
        return {
        "status": "ready",
        "authentication": "bearer",
        "gpu_worker": "serverless",
        }

    @web_app.post(
        "/generate",
        dependencies=[Depends(require_api_token)],
    )

    def generate(request: ReasoningRequest) -> dict:
        try:
            call = worker.generate.spawn(
                query=request.query,
                n_perspectives=request.n_perspectives,
            )

            return {
                "status": "queued",
                "call_id": call.object_id,
            }

        except Exception as error:
            logger.exception("Failed to queue generation")
            raise HTTPException(
                status_code=500,
                detail="Failed to queue generation.",
            ) from error

    @web_app.get(
        "/generate/{call_id}",
        dependencies=[Depends(require_api_token)],
    )
    def get_generation_result(call_id: str):
        try:
            call = modal.FunctionCall.from_id(call_id)

            try:
                result = call.get(timeout=0)

                return {
                    "status": "completed",
                    "result": result,
                }

            except TimeoutError:
                return {
                    "status": "running",
                    "result": None,
                }

        except Exception as error:
            logger.exception("Failed to retrieve generation result")
            raise HTTPException(
                status_code=500,
                detail="Failed to retrieve generation result.",
            ) from error

    return web_app
