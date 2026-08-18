"""Chat Skill — LLM text Q&A on NPU or CPU."""
import ctypes, time, os
from ctypes import *
from .base import Skill

# ---- RKLLM structs ----
class _E(Structure): _fields_ = [("a", c_int32), ("b", c_uint8 * 112)]
class _P(Structure):
    _fields_ = [
        ("model_path", c_char_p), ("max_context_len", c_int32), ("max_new_tokens", c_int32),
        ("top_k", c_int32), ("top_p", c_float), ("temperature", c_float),
        ("repeat_penalty", c_float), ("frequency_penalty", c_float), ("presence_penalty", c_float),
        ("mirostat", c_int32), ("mirostat_tau", c_float), ("mirostat_eta", c_float),
        ("skip_special_token", c_bool), ("is_async", c_bool),
        ("img_start", c_char_p), ("img_end", c_char_p), ("img_content", c_char_p),
        ("extend_param", _E),
    ]
class _EI(Structure): _fields_ = [("embed", POINTER(c_float)), ("n_tokens", c_size_t)]
class _TI(Structure): _fields_ = [("input_ids", POINTER(c_int32)), ("n_tokens", c_size_t)]
class _MI(Structure): _fields_ = [("prompt", c_char_p), ("image_embed", POINTER(c_float)), ("n_image_tokens", c_size_t)]
class _U(Union): _fields_ = [("prompt_input", c_char_p), ("embed_input", _EI), ("token_input", _TI), ("multimodal_input", _MI)]
class _INP(Structure): _anonymous_ = ("_u",); _fields_ = [("input_type", c_int32), ("_u", _U)]
class _LP(Structure): _fields_ = [("lora_adapter_name", c_char_p)]
class _PCP(Structure): _fields_ = [("save_prompt_cache", c_int32), ("prompt_cache_path", c_char_p)]
class _IP(Structure): _fields_ = [("mode", c_int32), ("lora_params", POINTER(_LP)), ("prompt_cache_params", POINTER(_PCP))]
class _R(Structure): _fields_ = [("text", c_char_p), ("token_id", c_int32), ("last_hidden_layer", c_void_p)]
_CALLBACK = CFUNCTYPE(None, POINTER(_R), c_void_p, c_int32)

NPU_MODEL = "/home/elf/Projects/models/Qwen2.5-0.5B-Instruct_W8A8_RK3588_CN.rkllm"
CPU_MODEL = "/home/elf/Projects/models/qwen2.5-0.5b-instruct-q2_k.gguf"


class ChatSkill(Skill):
    name = "chat"
    description = "Language Q&A - answers text questions using Qwen2.5 LLM"
    requires_camera = False
    requires_eeg = False

    def __init__(self, use_npu=True, allow_cloud=True):
        self._mode = None       # "npu" or "cpu"
        self._llm_lib = None
        self._llm_handle = None
        self._cb_fn = None
        self._cpu_model = None
        self._text_buf = []
        self._ttft = 0.0
        self._first = True
        self._use_npu = use_npu
        self._allow_cloud = allow_cloud
        self._chunk_handler = None

    def load(self) -> bool:
        if self._allow_cloud and self._load_cloud():
            return True
        if self._use_npu:
            if self._load_npu():
                return True
        return self._load_cpu()

    def is_ready(self) -> bool:
        return self._mode is not None

    def execute(self, question: str, max_tokens=128, on_chunk=None, system_prompt="", **kwargs) -> str:
        self._chunk_handler = on_chunk
        try:
            if self._mode == "npu":
                return self._ask_npu(question, max_tokens, system_prompt)
            elif self._mode == "cloud":
                return self._ask_cloud(question, max_tokens, system_prompt)
            elif self._mode == "cpu":
                return self._ask_cpu(question, max_tokens, system_prompt)
            raise RuntimeError("ChatSkill not loaded")
        finally:
            self._chunk_handler = None


    def _load_cloud(self):
        # Try Qwen (Dashscope) first, then DeepSeek.
        # QWEN_AUDIO_REALTIME_API_KEY is for audio-realtime WebSocket, not text chat.
        api_key = os.environ.get("QWEN_API_KEY", "").strip()
        if api_key:
            self._api_key = api_key
            self._api_url = os.environ.get("QWEN_API_ENDPOINT", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions").rstrip("/")
            self._api_model = os.environ.get("QWEN_MODEL", "qwen-turbo-latest").strip()
            self._cloud_timeout = float(os.environ.get("QWEN_TIMEOUT_SECONDS", "8"))
            self._mode = "cloud"
            print("[Chat] Qwen Cloud: model={}".format(self._api_model))
            return True

        api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        if api_key:
            self._api_key = api_key
            self._api_url = os.environ.get("DEEPSEEK_API_ENDPOINT", "https://api.deepseek.com/chat/completions").rstrip("/")
            self._api_model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat").strip()
            self._cloud_timeout = float(os.environ.get("DEEPSEEK_TIMEOUT_SECONDS", "8"))
            self._mode = "cloud"
            print("[Chat] DeepSeek Cloud: model={}".format(self._api_model))
            return True

        print("[Chat] No cloud API key found (checked QWEN_API_KEY / DEEPSEEK_API_KEY)")
        return False

    def _ask_cloud(self, question, max_tokens, system_prompt=""):
        from urllib.request import Request, urlopen
        from urllib.error import HTTPError, URLError
        import json as _json

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})

        body = _json.dumps({
            "model": self._api_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.7,
            "stream": False,
        }).encode("utf-8")

        headers = {
            "Authorization": "Bearer {}".format(self._api_key),
            "Content-Type": "application/json",
        }
        try:
            req = Request(self._api_url, data=body, headers=headers, method="POST")
            resp = urlopen(req, timeout=self._cloud_timeout)
            result = _json.loads(resp.read().decode("utf-8"))
            text = result["choices"][0]["message"]["content"].strip()
            if self._chunk_handler:
                self._chunk_handler(text)
            return text
        except HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError("Cloud API HTTP {}: {}".format(e.code, detail))
        except (URLError, OSError, _json.JSONDecodeError, KeyError) as e:
            raise RuntimeError("Cloud API failed: {}".format(e))

    def cleanup(self):
        if self._mode == "npu" and self._llm_lib and self._llm_handle:
            self._llm_lib.rkllm_destroy(self._llm_handle)
        if self._mode == "cpu" and self._cpu_model:
            self._cpu_model = None
        self._llm_handle = None
        self._mode = None
        self._text_buf = []

    # ---- NPU ----
    def _load_npu(self):
        if not os.path.isfile(NPU_MODEL):
            print("[Chat] NPU model not found:", NPU_MODEL)
            return False
        self._llm_lib = ctypes.CDLL("/usr/local/lib/librkllmrt.so")
        self._llm_lib.rkllm_createDefaultParam.restype = _P
        self._llm_lib.rkllm_init.argtypes = [POINTER(c_void_p), POINTER(_P), _CALLBACK]
        self._llm_lib.rkllm_init.restype = c_int32
        self._llm_lib.rkllm_run.argtypes = [c_void_p, POINTER(_INP), POINTER(_IP), c_void_p]
        self._llm_lib.rkllm_run.restype = c_int32
        self._llm_lib.rkllm_destroy.argtypes = [c_void_p]; self._llm_lib.rkllm_destroy.restype = c_int32

        def cb(r, u, s):
            if s >= 2: return
            now = time.monotonic()
            if self._first: self._ttft = now; self._first = False
            if r and r.contents.text:
                chunk = r.contents.text
                self._text_buf.append(chunk)
                if self._chunk_handler:
                    self._chunk_handler(chunk)
        self._cb_fn = _CALLBACK(cb)

        param = self._llm_lib.rkllm_createDefaultParam()
        param.model_path = NPU_MODEL.encode()
        # Voice replies must be short. Smaller KV/output limits also reduce
        # NPU memory pressure and time-to-playback on the 4 GiB device.
        # Voice turns are bounded to 100 spoken characters. 384 tokens leaves
        # ample room for the prompt and full reply while trimming unused KV RAM.
        param.max_context_len = 384; param.max_new_tokens = 80
        param.top_k = 1; param.top_p = 0.85; param.temperature = 0.5
        param.repeat_penalty = 1.1; param.skip_special_token = True
        h = c_void_p()

        t0 = time.time()
        ret = self._llm_lib.rkllm_init(byref(h), byref(param), self._cb_fn)
        if ret != 0:
            print("[Chat] NPU init failed:", ret)
            return False
        self._llm_handle = h
        self._mode = "npu"
        print("[Chat] NPU loaded ({:.0f}s)".format(time.time() - t0))
        return True

    def _ask_npu(self, question, max_tokens, system_prompt=""):
        nl = chr(10)
        parts = []
        if system_prompt:
            parts.append("<|im_start|>system")
            parts.append(system_prompt)
            parts.append("<|im_end|>")
        parts.append("<|im_start|>user")
        parts.append(question)
        parts.append("<|im_end|>")
        parts.append("<|im_start|>assistant")
        parts.append("")
        p = nl.join(parts)
        self._text_buf = []; self._first = True; started = time.monotonic()
        inp = _INP(); inp.input_type = 0; inp.prompt_input = p.encode()
        iparam = _IP(); iparam.mode = 0; iparam.lora_params = None; iparam.prompt_cache_params = None
        ret = self._llm_lib.rkllm_run(self._llm_handle, byref(inp), byref(iparam), None)
        if ret != 0:
            raise RuntimeError(f"RKLLM inference failed: {ret}")
        raw = b"".join(self._text_buf)
        ended = time.monotonic()
        ttft = max(0.0, self._ttft - started) if self._ttft else 0.0
        print(f"[Chat] latency: ttft={ttft:.2f}s total={ended-started:.2f}s")
        return raw.decode("utf-8", errors="replace").strip()

    # ---- CPU ----
    def _load_cpu(self):
        try:
            from llama_cpp import Llama
            self._cpu_model = Llama(model_path=CPU_MODEL, n_ctx=2048, n_threads=4, verbose=False)
            self._mode = "cpu"
            print("[Chat] CPU loaded")
            return True
        except Exception as e:
            print("[Chat] CPU error:", e)
            return False

    def _ask_cpu(self, question, max_tokens, system_prompt=""):
        im_s, im_e = "<|im_start|>", "<|im_end|>"
        nl = chr(10)
        parts = []
        if system_prompt:
            parts.extend([im_s + "system", system_prompt + im_e])
        parts.extend([im_s + "user", question + im_e, im_s + "assistant", ""])
        p = nl.join(parts)
        result = self._cpu_model.create_completion(p, max_tokens=max_tokens, temperature=0.7, stop=[im_e, im_s])
        text = result["choices"][0]["text"].strip()
        if self._chunk_handler and text:
            self._chunk_handler(text)
        return text
