"""Local, single-model CodeGenAI Studio server. Generated text is never executed."""
import argparse
import ast
import asyncio
import logging
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from peft import PeftModel
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, TextStreamer

ROOT = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
WEIGHTS = ["config.json", "generation_config.json", "model.safetensors"]
SYSTEM_PROMPT = "You are a Python coding assistant. Write correct code. Respond with a single code block."
log = logging.getLogger("uvicorn.error")


def base_directory():
    bundled = ROOT / "base_model"
    if all((bundled / name).is_file() for name in WEIGHTS):
        return bundled
    options = dict(repo_id=MODEL_ID, revision=REVISION, allow_patterns=WEIGHTS)
    try:
        cached = Path(snapshot_download(**options, local_files_only=True))
        if all((cached / name).is_file() for name in WEIGHTS):
            return cached
    except (LocalEntryNotFoundError, FileNotFoundError):
        pass
    print("Downloading Qwen weights (about 3.1 GB). Keep this window open.", flush=True)
    return Path(snapshot_download(**options))


def load_model():
    adapter = ROOT / "adapter"
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("Missing adapter weights. Extract the entire Studio ZIP first.")
    tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True)
    dtype = torch.float32
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    base = AutoModelForCausalLM.from_pretrained(base_directory(), dtype=dtype, local_files_only=True)
    tuned = PeftModel.from_pretrained(base, adapter, local_files_only=True).to(device).eval()
    return tokenizer, tuned


device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer, model = load_model()
app = FastAPI(docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])


class Source(BaseModel):
    code: str = Field(max_length=100_000)


@app.post("/syntax")
def syntax(source: Source):
    try:
        tree = ast.parse(source.code, filename="output.py")
        if not tree.body:
            return {"ok": False, "error": "Enter at least one Python statement.", "line": None}
        compile(tree, "output.py", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return {"ok": False, "error": exc.msg, "line": exc.lineno}
    except (ValueError, RecursionError, OverflowError) as exc:
        return {"ok": False, "error": str(exc), "line": None}
    return {"ok": True, "error": None, "line": None}


class RunID(BaseModel):
    id: str = Field(min_length=1, max_length=128)


class Prompt(RunID):
    prompt: str = Field(min_length=1, max_length=16000)
    limit: int = Field(ge=64, le=2048)
    mode: Literal["tuned", "base"] = "tuned"


class Generation(StoppingCriteria):
    """Each request owns its queue and cancellation flag, including after disconnect."""

    def __init__(self, params):
        self.params = params
        self.loop = asyncio.get_running_loop()
        self.output = asyncio.Queue()
        self.cancelled = threading.Event()

    def __call__(self, input_ids, scores, **kwargs):
        return self.cancelled.is_set()

    def push(self, item):
        self.loop.call_soon_threadsafe(self.output.put_nowait, item)

    def run(self):
        class Stream(TextStreamer):
            def on_finalized_text(_, text, stream_end=False):
                if text:
                    self.push(text)

        try:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.params.prompt.strip()},
            ]
            inputs = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_tensors="pt", return_dict=True,
            )
            if inputs.input_ids.shape[1] + self.params.limit > model.config.max_position_embeddings:
                self.push(HTTPException(400, "Shorten the prompt or reduce max tokens."))
                return
            if self.cancelled.is_set():
                return
            streamer = Stream(tokenizer, skip_prompt=True, skip_special_tokens=True)
            # Only one worker may touch PEFT while the adapter is temporarily disabled.
            context = model.disable_adapter() if self.params.mode == "base" else nullcontext()
            with torch.inference_mode(), context:
                model.generate(
                    **inputs.to(device), streamer=streamer, max_new_tokens=self.params.limit,
                    do_sample=False, repetition_penalty=1.0, temperature=None, top_k=None, top_p=None,
                    stopping_criteria=[self], pad_token_id=tokenizer.pad_token_id,
                )
        except torch.cuda.OutOfMemoryError:
            log.exception("GPU memory exhausted")
            self.push(HTTPException(503, "GPU memory is full. Close other GPU apps or shorten the prompt."))
        except Exception:
            log.exception("Generation failed")
            self.push(HTTPException(500, "Generation failed. Check the Studio terminal and try a shorter prompt."))
        finally:
            self.loop.call_soon_threadsafe(self.finish)

    def finish(self):
        global active
        active = None
        self.output.put_nowait(None)

    async def stream(self, item):
        try:
            while item is not None:
                if isinstance(item, HTTPException):
                    # Streaming headers are already sent. End the connection as a failed request.
                    raise RuntimeError(item.detail)
                yield item
                item = await self.output.get()
        finally:
            self.cancelled.set()


# All access to the active slot runs on the ASGI event loop. Workers release it
# only after generate() exits and the base/tuned adapter state has been restored.
active: Generation | None = None


@app.get("/")
async def index():
    return FileResponse(ROOT / "studio.html", headers={"Cache-Control": "no-store"})


@app.get("/status")
async def status():
    return {
        "studio_version": 3,
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "busy": active is not None,
    }


@app.post("/stop")
async def stop(request: RunID):
    if active is None or active.params.id != request.id:
        return {"stopped": False}
    active.cancelled.set()
    return {"stopped": True}


@app.post("/generate")
async def generate(params: Prompt, request: Request):
    global active
    if not params.prompt.strip():
        raise HTTPException(400, "Enter a Python request first.")
    if active is not None:
        raise HTTPException(409, "Another generation is active. Wait for it to finish and try again.")
    job = Generation(params)
    active = job
    try:
        threading.Thread(target=job.run, daemon=True).start()
    except RuntimeError:
        active = None
        raise HTTPException(503, "Could not start a worker. Restart Studio.")
    # Delay HTTP headers so model/input errors can be reported as JSON.
    try:
        while True:
            try:
                first = await asyncio.wait_for(job.output.get(), timeout=0.5)
                break
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    job.cancelled.set()
                    raise HTTPException(499, "Client disconnected.")
    except asyncio.CancelledError:
        job.cancelled.set()
        raise
    if isinstance(first, HTTPException):
        raise first
    return StreamingResponse(job.stream(first), media_type="text/plain", headers={"Cache-Control": "no-store"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=int(os.getenv("CODEGENAI_PORT", "7865")))
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port)
