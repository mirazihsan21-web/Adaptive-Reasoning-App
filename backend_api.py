import gc
import logging
import os
import re
import textwrap
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from peft import PeftConfig, PeftModel
from pydantic import BaseModel, Field, field_validator
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from api_security import bearer_token_is_valid, host_is_loopback

# ============================================================
# Configuration
# ============================================================

LOGGER = logging.getLogger("qwen_multi_reasoning")
PROJECT_DIR = Path(__file__).resolve().parent


def environment_flag(name: str, default: bool = False) -> bool:
    """Read a conventional true/false environment variable."""
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


MODEL_DIR = (
    Path(
        os.getenv(
            "MODEL_DIR",
            str(PROJECT_DIR / "qwen2.5-rl-reasoning-adapter"),
        )
    )
    .expanduser()
    .resolve()
)

BASE_MODEL_FALLBACK = "Qwen/Qwen2.5-Math-7B-Instruct"
BASE_MODEL_REVISION = os.getenv("BASE_MODEL_REVISION", "").strip() or None

JUDGE_MODEL_NAME = os.getenv(
    "JUDGE_MODEL_NAME",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
)
JUDGE_MODEL_REVISION = os.getenv("JUDGE_MODEL_REVISION", "").strip() or None

# Writes and reads code. The math model is not reliable at that.
CODE_MODEL_NAME = os.getenv("CODE_MODEL_NAME", "Qwen/Qwen2.5-Coder-7B-Instruct")

API_TOKEN = os.getenv("API_TOKEN", "").strip()
POLICY_LOAD_IN_4BIT = environment_flag("POLICY_LOAD_IN_4BIT")
ALLOW_VERBOSE_LOGGING = environment_flag("ALLOW_VERBOSE_LOGGING")

model = None
tokenizer = None
judge_model = None
judge_tokenizer = None
code_model = None
code_tokenizer = None
policy_model_name: str | None = None

# Only run one complete workflow at a time.
generation_lock = Lock()


# ============================================================
# Model loading
# ============================================================


def load_models() -> None:
    global model
    global tokenizer
    global judge_model
    global judge_tokenizer
    global policy_model_name

    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")

    using_cuda = torch.cuda.is_available()

    if using_cuda:
        policy_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
    else:
        policy_dtype = torch.float32

    policy_arguments = {
        "low_cpu_mem_usage": True,
        "torch_dtype": policy_dtype,
        "attn_implementation": "sdpa",
    }

    if using_cuda:
        policy_arguments["device_map"] = "auto"

        if POLICY_LOAD_IN_4BIT:
            policy_arguments["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=policy_dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
    elif POLICY_LOAD_IN_4BIT:
        LOGGER.warning("POLICY_LOAD_IN_4BIT is ignored because CUDA is unavailable.")

    # --------------------------------------------------------
    # Load trained Qwen policy
    # --------------------------------------------------------

    is_adapter = (MODEL_DIR / "adapter_config.json").exists()

    if is_adapter:
        peft_config = PeftConfig.from_pretrained(str(MODEL_DIR))

        base_model_name = peft_config.base_model_name_or_path or BASE_MODEL_FALLBACK
        policy_model_name = base_model_name

        base_revision = BASE_MODEL_REVISION or getattr(
            peft_config,
            "revision",
            None,
        )
        if base_revision:
            policy_arguments["revision"] = base_revision

        LOGGER.info("Loading Qwen base model: %s", base_model_name)

        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            **policy_arguments,
        )

        LOGGER.info("Loading trained adapter from the configured model directory")

        model = PeftModel.from_pretrained(
            base_model,
            str(MODEL_DIR),
            is_trainable=False,
        )

    else:
        policy_model_name = MODEL_DIR.name
        LOGGER.info("Loading merged model from the configured model directory")

        model = AutoModelForCausalLM.from_pretrained(
            str(MODEL_DIR),
            **policy_arguments,
        )

    tokenizer_source = (
        base_model_name
        if is_adapter
        else str(MODEL_DIR)
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=base_revision if is_adapter else None,
        use_fast=False,
    )  

    tokenizer.padding_side = "left"

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.eval()

    LOGGER.info("Qwen model loaded on %s", model.device)

    # --------------------------------------------------------
    # Load DeepSeek human-friendly summarizer
    # --------------------------------------------------------

    LOGGER.info("Loading summarizer: %s", JUDGE_MODEL_NAME)

    judge_tokenizer_arguments = {}
    if JUDGE_MODEL_REVISION:
        judge_tokenizer_arguments["revision"] = JUDGE_MODEL_REVISION

    judge_tokenizer = AutoTokenizer.from_pretrained(
        JUDGE_MODEL_NAME,
        **judge_tokenizer_arguments,
    )

    judge_tokenizer.padding_side = "left"

    if judge_tokenizer.pad_token is None:
        judge_tokenizer.pad_token = judge_tokenizer.eos_token

    if using_cuda:
        judge_quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=policy_dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

        judge_model_arguments = {
            "device_map": "auto",
            "quantization_config": judge_quantization,
            "torch_dtype": policy_dtype,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        if JUDGE_MODEL_REVISION:
            judge_model_arguments["revision"] = JUDGE_MODEL_REVISION

        judge_model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL_NAME,
            **judge_model_arguments,
        )

    else:
        judge_model_arguments = {
            "torch_dtype": torch.float32,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        if JUDGE_MODEL_REVISION:
            judge_model_arguments["revision"] = JUDGE_MODEL_REVISION

        judge_model = AutoModelForCausalLM.from_pretrained(
            JUDGE_MODEL_NAME,
            **judge_model_arguments,
        )

    judge_model.eval()

    LOGGER.info("Summarizer loaded on %s", judge_model.device)


def load_code_model() -> None:
    """Load the code model the first time a code question comes in."""
    global code_model
    global code_tokenizer

    if code_model is not None:
        return

    arguments = {"low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        arguments |= {
            "device_map": {"": 0},
            "torch_dtype": dtype,
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            ),
        }

    LOGGER.info("Loading code model: %s", CODE_MODEL_NAME)
    code_tokenizer = AutoTokenizer.from_pretrained(CODE_MODEL_NAME)
    code_model = AutoModelForCausalLM.from_pretrained(CODE_MODEL_NAME, **arguments)
    code_model.eval()


def unload_models() -> None:
    """Release model references when the application container shuts down."""
    global model
    global tokenizer
    global judge_model
    global judge_tokenizer
    global code_model
    global code_tokenizer

    code_model = None
    code_tokenizer = None
    model = None
    tokenizer = None
    judge_model = None
    judge_tokenizer = None
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# FastAPI startup
# ============================================================


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        load_models()
        yield
    finally:
        unload_models()


bearer_scheme = HTTPBearer(auto_error=False)


def require_api_token(
    request: Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(bearer_scheme),
    ],
) -> None:
    """Require the configured bearer token while allowing token-free local use."""
    if not API_TOKEN:
        client_host = request.client.host if request.client else None
        if not host_is_loopback(client_host):
            raise HTTPException(
                status_code=403,
                detail=(
                    "Token-free access is restricted to the local machine. "
                    "Configure API_TOKEN for network access."
                ),
            )
        return

    authorization_header = None
    if credentials is not None:
        authorization_header = f"{credentials.scheme} {credentials.credentials}"

    if not bearer_token_is_valid(API_TOKEN, authorization_header):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


app = FastAPI(
    title="Qwen Multi-Reasoning API",
    version="1.1.0",
    lifespan=lifespan,
)


# ============================================================
# Request schema
# ============================================================


class ReasoningRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=20_000,
    )

    n_perspectives: int = Field(
        default=3,
        ge=0,
        le=3,
    )

    @field_validator("query")
    @classmethod
    def query_must_contain_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must contain non-whitespace text")
        return value


# ============================================================
# Prompt builders
# ============================================================

SYSTEM_HEADER = "You are a rigorous analytical reasoner."
CHAT_CONTROL_TOKENS = ("<|im_start|>", "<|im_end|>")


def sanitize_chat_content(value: str) -> str:
    """Prevent untrusted text from injecting additional ChatML message roles."""
    sanitized = value
    for token in CHAT_CONTROL_TOKENS:
        sanitized = sanitized.replace(token, token.replace("<|", "< |"))
    return sanitized


LANGUAGE = r"(?:python|java|javascript|typescript|c\+\+|c#|php|sql|html|css|bash)"
CODE_REQUEST = re.compile(
    r"\b(?:write|create|implement|make|build|give|fix|debug|complete|convert|develop|refactor|improve)\b"
    rf"[^\n]*?(?:\b{LANGUAGE}(?!\w)|\b(?:program|script|algorithm|bug)\b|(?<!digit )\bcode (?:for|that|which|to)\b"
    r"|\bfunction (?:that|which|to(?! (?:max|min))|named|called)\b)",
    re.IGNORECASE,
)
CONTAINS_CODE = re.compile(
    rf"\b{LANGUAGE}(?!\w)|\bprint\s*\(|\bdef \w+\(|console\.log|\b(?:this|following) (?:code|program|script|function)\b"
    r"|\bbug in\b",
    re.IGNORECASE,
)
ASKS_OUTPUT = re.compile(
    r"\bwhat (?:does|do|will|would|is|gets?)\b[^\n]*\b(?:print|printed|prints|output|outputs|display|log)\b",
    re.IGNORECASE,
)
LOGIC_HINT = (
    "\n\nThink step by step, check the reasoning, then put the final answer in \\boxed{}."
)
CODE_HINT = (
    "\n\nWrite the code in a code block, then explain it in a few short sentences. "
    "Do not mention perspectives."
)
OUTPUT_HINT = (
    "\n\nGo through the code line by line and write down the value of every variable "
    "after each line. End with a ```output code block that holds exactly what is printed."
)


def uses_code_model(user_query: str) -> bool:
    return bool(CODE_REQUEST.search(user_query) or CONTAINS_CODE.search(user_query))


def add_hint(user_query: str) -> str:
    """Math questions stay as they are. Code and logic questions get a hint."""
    if uses_code_model(user_query):
        if CODE_REQUEST.search(user_query):
            return user_query + CODE_HINT
        return user_query + (OUTPUT_HINT if ASKS_OUTPUT.search(user_query) else "")
    if not re.search(r"\d", user_query):
        return user_query + LOGIC_HINT
    return user_query


def printed_output(text: str) -> str:
    """Return the last ```output block, or nothing."""
    blocks = re.findall(r"```output[ \t]*\n(.*?)\n?```", text, flags=re.DOTALL)
    return f"```output\n{blocks[-1]}\n```" if blocks else ""


def build_initial_prompt(user_query: str) -> str:
    safe_query = sanitize_chat_content(user_query)
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_HEADER}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{safe_query}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_reflection_prompt(
    user_query: str,
    prior_answer: str,
    perspective: str,
) -> str:
    safe_query = sanitize_chat_content(user_query)
    safe_prior_answer = sanitize_chat_content(prior_answer)
    safe_perspective = sanitize_chat_content(perspective)
    return (
        "<|im_start|>system\n"
        f"{SYSTEM_HEADER}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Original problem: {safe_query}\n\n"
        f"A previous solution concluded:\n"
        f"{safe_prior_answer}\n\n"
        f"Now reconsider from a different angle: "
        f"{safe_perspective}\n"
        "Provide your response in the appropriate "
        "format (<think> or <short>).<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_synthesis_prompt(
    user_query: str,
    all_reasoning: list[str],
) -> str:
    safe_query = sanitize_chat_content(user_query)
    reasoning_block = "\n\n---\n\n".join(
        f"Perspective {index + 1}:\n{sanitize_chat_content(reasoning)}"
        for index, reasoning in enumerate(all_reasoning)
    )

    return (
        "<|im_start|>system\n"
        f"{SYSTEM_HEADER}<|im_end|>\n"
        "<|im_start|>user\n"
        f"Problem: {safe_query}\n\n"
        "Below are multiple reasoning perspectives "
        "on this problem:\n\n"
        f"{reasoning_block}\n\n"
        "Synthesize these perspectives and provide "
        "the final correct solution.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


# ============================================================
# Qwen generation
# ============================================================


@torch.inference_mode()
def generate(
    prompt: str,
    max_new_tokens: int = 600,
    use_code_model: bool = False,
    careful: bool = False,
) -> str:
    """Generate one answer. careful is for code and logic: less random, and free
    to repeat brackets and quotes."""
    writer, writer_tokenizer = (
        (code_model, code_tokenizer) if use_code_model else (model, tokenizer)
    )
    inputs = writer_tokenizer(
        prompt,
        return_tensors="pt",
    ).to(writer.device)

    input_length = inputs["input_ids"].shape[-1]

    outputs = writer.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=0.3 if careful else 0.7,
        top_p=0.9,
        repetition_penalty=1.0 if careful else 1.1,
        pad_token_id=writer_tokenizer.eos_token_id,
        eos_token_id=writer_tokenizer.eos_token_id,
    )

    decoded = writer_tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    )

    for stop_tag in (
        "</short>",
        "</think>",
        "<|im_end|>",
    ):
        stop_index = decoded.find(stop_tag)

        if stop_index != -1:
            decoded = decoded[: stop_index + len(stop_tag)]
            break

    return decoded.strip()


# ============================================================
# Output extraction
# ============================================================


def extract_tag(text: str, tag: str) -> str:
    pattern = re.compile(
        rf"<{re.escape(tag)}>"
        rf"(.*?)"
        rf"(?:</{re.escape(tag)}>|$)",
        re.DOTALL | re.IGNORECASE,
    )

    match = pattern.search(text)

    return match.group(1).strip() if match else ""


def extract_answer(raw: str) -> str:
    short_content = extract_tag(raw, "short")

    if short_content:
        return short_content

    think_content = extract_tag(raw, "think")

    if think_content:
        return think_content

    return raw.strip()


# ============================================================
# DeepSeek human-friendly summarization
# ============================================================


@torch.inference_mode()
def summarize_reasoning(
    user_query: str,
    worked_solution: str,
    final_answer: str,
    max_tokens: int = 1048,
) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                "Explain the solution to this problem to a student "
                "in plain English.\n\n"
                f"Problem:\n{user_query}\n\n"
                f"Worked solution:\n{worked_solution}\n\n"
                f"Checked final answer:\n{final_answer}\n\n"
                "Write short numbered steps. Each step must use the real "
                "details of this problem, not general advice: the numbers "
                "and calculation for math, and the facts used for logic. "
                "If the worked solution and the checked final answer "
                "disagree, follow the checked final answer. Do not mention "
                "perspectives, reviews or these instructions. End with one "
                "line that gives the final answer."
            ),
        },
    ]

    prompt = judge_tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = judge_tokenizer(
        [prompt],
        return_tensors="pt",
    ).to(judge_model.device)

    input_length = inputs["input_ids"].shape[-1]

    outputs = judge_model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=0.3,
        do_sample=True,
        pad_token_id=judge_tokenizer.eos_token_id,
        eos_token_id=judge_tokenizer.eos_token_id,
    )

    decoded = judge_tokenizer.decode(
        outputs[0][input_length:],
        skip_special_tokens=True,
    )

    # The summarizer is used only for readable prose; never return its own
    # hidden reasoning block when it emits one.
    closing_tags = list(re.finditer(r"</think>", decoded, flags=re.IGNORECASE))
    if closing_tags:
        cleaned = decoded[closing_tags[-1].end() :].strip()
    elif outputs.shape[-1] - input_length >= max_tokens:
        # ran out of room while still thinking, so there is no explanation
        cleaned = ""
    else:
        cleaned = re.sub(
            r"<think>.*\Z",
            "",
            decoded,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    if not cleaned:
        LOGGER.warning("The summarizer returned no visible explanation text")

    return cleaned


def explain_code(user_query: str, final_answer: str) -> str:
    """The code model explains code better than the small summarizer."""
    question = (
        f"Question:\n{user_query}\n\nChecked answer:\n{final_answer}\n\n"
        "Explain this answer to a beginner in 3 to 6 short numbered steps, in plain "
        "English. Say what each part of the code does. Do not repeat the full code."
    )
    return generate(
        build_initial_prompt(question),
        max_new_tokens=400,
        use_code_model=True,
        careful=True,
    )


# ============================================================
# Multi-reasoning workflow
# ============================================================

REFLECTION_PERSPECTIVES = [
    (
        "Could this be solved a completely different "
        "way? Explore an alternative approach."
    ),
    ("What are the edge cases or failure modes of the current solution?"),
    ("How would the outcome change if we reframe the problem from first principles?"),
]


def multi_reasoning_workflow(
    user_query: str,
    n_perspectives: int = 3,
    verbose: bool = False,
) -> dict:
    perspectives = REFLECTION_PERSPECTIVES[:n_perspectives]

    all_reasoning: list[str] = []
    is_code = uses_code_model(user_query)
    if is_code:
        load_code_model()
    model_query = add_hint(user_query)
    careful = is_code or model_query != user_query

    # --------------------------------------------------------
    # Initial solution
    # --------------------------------------------------------

    if verbose:
        print("=" * 60)
        print("PASS 1 -- Initial solution")
        print("=" * 60)

    initial_prompt = build_initial_prompt(model_query)

    initial_raw = generate(
        initial_prompt,
        max_new_tokens=600,
        use_code_model=is_code,
        careful=careful,
    )

    initial_think = extract_tag(
        initial_raw,
        "think",
    )

    initial_short = extract_tag(
        initial_raw,
        "short",
    )

    initial_answer = initial_short or initial_think or initial_raw

    all_reasoning.append(initial_raw)

    if verbose:
        print(f"Raw Output:\n{textwrap.fill(initial_raw, 80)}\n")

    # --------------------------------------------------------
    # Reflections
    # --------------------------------------------------------

    for index, perspective in enumerate(
        perspectives,
        start=2,
    ):
        if verbose:
            print("=" * 60)
            print(f"PASS {index} -- Reflection: {perspective}")
            print("=" * 60)

        reflection_prompt = build_reflection_prompt(
            model_query,
            initial_answer,
            perspective,
        )

        reflection_raw = generate(
            reflection_prompt,
            max_new_tokens=600,
            use_code_model=is_code,
            careful=careful,
        )

        all_reasoning.append(reflection_raw)

        if verbose:
            print(f"Perspective:\n{perspective}\n")
            print(f"Raw Output:\n{textwrap.fill(reflection_raw, 80)}\n")

    # --------------------------------------------------------
    # Final synthesis
    # --------------------------------------------------------

    if verbose:
        print("=" * 60)
        print("FINAL PASS -- Synthesis")
        print("=" * 60)

    synthesis_prompt = build_synthesis_prompt(
        model_query,
        all_reasoning,
    )

    synthesis_raw = generate(
        synthesis_prompt,
        max_new_tokens=1024,
        use_code_model=is_code,
        careful=careful,
    )

    synthesis_short = extract_tag(
        synthesis_raw,
        "short",
    )

    final_short = synthesis_short if synthesis_short else extract_answer(synthesis_raw)

    if is_code and ASKS_OUTPUT.search(user_query):
        final_short = printed_output(synthesis_raw) or final_short

    if is_code:
        human_friendly = explain_code(user_query, final_short)
    else:
        # the small model sometimes runs out of room, so it gets a second try
        human_friendly = summarize_reasoning(
            user_query, initial_answer, final_short
        ) or summarize_reasoning(user_query, initial_answer, final_short)

    # --------------------------------------------------------
    # Assemble all reasoning
    # --------------------------------------------------------

    reasoning_sections = []

    for index, reasoning in enumerate(
        all_reasoning,
        start=1,
    ):
        label = "Initial solution" if index == 1 else f"Reflection {index - 1}"

        reasoning_sections.append(f"[{label}]\n{reasoning}")

    reasoning_sections.append(f"[Synthesis / validation]\n{synthesis_raw}")

    reasoning_block = "\n\n".join(reasoning_sections)

    return {
        "think": reasoning_block.strip(),
        "short": final_short.strip(),
        "raw": synthesis_raw.strip(),
        "human_friendly": (human_friendly.strip()),
    }


# ============================================================
# Exact response formatting
# ============================================================


def generate_answer(
    query: str,
    n_perspectives: int = 3,
    verbose: bool = False,
) -> str:
    output = multi_reasoning_workflow(
        user_query=query,
        n_perspectives=n_perspectives,
        verbose=verbose,
    )

    separator = "━" * 60

    return (
        f"{separator}\n"
        "STRUCTURED OUTPUT\n"
        f"{separator}\n"
        "<think>\n"
        f"{output['think']}\n"
        "</think>\n\n"
        "<short>\n"
        f"{output['short']}\n"
        "</short>\n\n"
        f"{separator}\n"
        "REASONING SUMMARIZATION\n"
        f"{separator}\n"
        f"{output['human_friendly']}"
    )


# ============================================================
# API endpoints
# ============================================================


@app.get(
    "/health",
    dependencies=[Depends(require_api_token)],
)
def health():
    return {
        "status": "ready",
        "policy_model": policy_model_name,
        "judge_model": JUDGE_MODEL_NAME,
        "policy_device": (str(model.device) if model is not None else None),
        "judge_device": (str(judge_model.device) if judge_model is not None else None),
        "authentication": ("bearer" if API_TOKEN else "disabled"),
    }


@app.post(
    "/generate",
    response_class=PlainTextResponse,
    dependencies=[Depends(require_api_token)],
)
def generate_endpoint(
    request: ReasoningRequest,
) -> PlainTextResponse:
    if (
        model is None
        or tokenizer is None
        or judge_model is None
        or judge_tokenizer is None
    ):
        raise HTTPException(
            status_code=503,
            detail="Models have not finished loading.",
        )

    try:
        with generation_lock:
            formatted_answer = generate_answer(
                query=request.query,
                n_perspectives=(request.n_perspectives),
                verbose=ALLOW_VERBOSE_LOGGING,
            )

        return PlainTextResponse(
            content=formatted_answer,
            headers={"Cache-Control": "no-store"},
        )

    except torch.cuda.OutOfMemoryError as error:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        LOGGER.exception("GPU memory was exhausted during generation")
        raise HTTPException(
            status_code=503,
            detail=(
                "GPU out of memory. Reduce n_perspectives or use a GPU with more VRAM."
            ),
        ) from error

    except Exception as error:
        LOGGER.exception("Generation failed")
        raise HTTPException(
            status_code=500,
            detail="Generation failed. Check the backend logs for details.",
        ) from error


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
    )
